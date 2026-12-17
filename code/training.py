import time
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from models import build_model, logits_of
from metrics import binary_metrics
from performance_benchmark import benchmark_memory, count_parameters
from energy_benchmark import EnergyMeter


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    """Make DataLoader workers (random flips) reproducible."""
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def composite_loss(logits, targets):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1e-6
    dice_loss = 1.0 - (2.0 * inter / denom).mean()
    return 0.5 * bce + 0.5 * dice_loss


def train_epoch(model, loader, optimizer, device, scaler=None):
    model.train()
    total_loss = 0.0
    n = 0
    for images, masks, _ in loader:
        images = images.to(device)
        masks = masks.to(device)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = logits_of(model, images)
                loss = composite_loss(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = logits_of(model, images)
            loss = composite_loss(logits, masks)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * len(images)
        n += len(images)
    return total_loss / max(1, n)


@torch.no_grad()
def validation_loss(model, loader, device):
    model.eval()
    total_loss = 0.0
    n = 0
    for images, masks, _ in loader:
        images = images.to(device)
        masks = masks.to(device)
        logits = logits_of(model, images)
        loss = composite_loss(logits, masks)
        total_loss += float(loss.item()) * len(images)
        n += len(images)
    return total_loss / max(1, n)


@torch.no_grad()
def evaluate_semantic(model, loader, device, threshold=0.5):
    model.eval()
    rows = []
    for images, masks, paths in loader:
        images = images.to(device)
        probs = torch.sigmoid(logits_of(model, images))
        preds = (probs >= threshold).cpu().numpy()
        targets = (masks.numpy() >= 0.5)
        for i in range(len(images)):
            m = binary_metrics(preds[i, 0], targets[i, 0])
            m["path"] = paths[i]
            rows.append(m)
    return pd.DataFrame(rows)


def train_and_eval_semantic_model(
    model_name,
    train_dataset,
    val_dataset,
    test_dataset,
    cfg,
    device,
    checkpoint_path,
):
    batch_size = cfg.get("batch_size", 4)
    num_workers = cfg.get("num_workers", 0) if device == "cpu" else cfg.get("num_workers", 2)
    
    # drop the last incomplete batch (BatchNorm fails on a batch of size 1)
    drop = len(train_dataset) > batch_size
    g = torch.Generator()
    g.manual_seed(int(cfg.get("_run_seed", cfg.get("seed", 42))))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              drop_last=drop, worker_init_fn=seed_worker, generator=g)
    
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_model(model_name, pretrained=cfg.get("training", {}).get("pretrained", True)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.get("learning_rate", 1e-4),
        weight_decay=cfg.get("training", {}).get("weight_decay", 1e-4),
    )
    use_amp = cfg.get("amp", True) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_val = float("inf")
    patience = cfg.get("training", {}).get("patience", 8)
    no_imp = 0
    history = []

    t0 = time.perf_counter()
    with EnergyMeter(device) as meter:
        for epoch in range(cfg.get("epochs", 20)):
            tr_loss = train_epoch(model, train_loader, optimizer, device, scaler)
            va_loss = validation_loss(model, val_loader, device)
            history.append({"epoch": epoch + 1, "train_loss": tr_loss, "val_loss": va_loss})
            print(f"  [{model_name}] Epoch {epoch+1:02d}/{cfg['epochs']:02d} | Train={tr_loss:.4f} | Val={va_loss:.4f}")
            if va_loss < best_val:
                best_val = va_loss
                no_imp = 0
                torch.save(model.state_dict(), checkpoint_path)
            else:
                no_imp += 1
                if no_imp >= patience:
                    print(f"  [{model_name}] Early stopping at epoch {epoch+1}")
                    break

    train_minutes = (time.perf_counter() - t0) / 60.0
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))

    df_test = evaluate_semantic(model, test_loader, device, threshold=cfg.get("threshold", 0.5))

    # latency and inference energy are measured afterwards with the unified
    # protocol (performance_benchmark.benchmark_predictor)
    dummy = torch.randn(1, 3, cfg.get("image_size", 512), cfg.get("image_size", 512))
    summary_stats = {
        "train_minutes": float(train_minutes),
        "epochs_run": len(history),
        "params": count_parameters(model),
        **benchmark_memory(model, dummy, device),
        "_meter": meter.result,
    }
    return model, df_test, summary_stats, history
