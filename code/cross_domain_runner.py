import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from dataset_adapters import get_split_pairs, BinarySegDataset
from models import build_model
from training import evaluate_semantic


def run_cross_domain(cfg, trained_checkpoints, output_dir, max_eval_images=None):
    os.makedirs(output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = cfg["datasets"]
    all_rows = []

    for (src_name, model_name, seed), ckpt_path in trained_checkpoints.items():
        if model_name not in ("unet", "deeplabv3", "fpn", "fcn"):
            continue
        model = build_model(model_name, pretrained=False).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

        for tgt_name, tgt_cfg in datasets.items():
            _, _, tgt_test_pairs = get_split_pairs(tgt_cfg, seed=seed)
            if max_eval_images is not None:
                tgt_test_pairs = tgt_test_pairs[:max_eval_images]
            if len(tgt_test_pairs) == 0:
                continue
            tgt_ds = BinarySegDataset(
                tgt_test_pairs,
                size=cfg.get("image_size", 512),
                augment=False,
                positive_values=tgt_cfg.get("positive_values"),
            )
            tgt_loader = DataLoader(tgt_ds, batch_size=cfg.get("batch_size", 4), shuffle=False)
            df_eval = evaluate_semantic(model, tgt_loader, device, threshold=cfg.get("threshold", 0.5))
            df_eval["source_dataset"] = src_name
            df_eval["target_dataset"] = tgt_name
            df_eval["model"] = model_name
            df_eval["seed"] = seed
            all_rows.append(df_eval)

        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    if not all_rows:
        return pd.DataFrame()
    full_df = pd.concat(all_rows, ignore_index=True)
    full_df.to_csv(os.path.join(output_dir, "cross_domain_all.csv"), index=False)
    summary = full_df.groupby(["source_dataset", "target_dataset", "model"])[["iou", "f1", "recall", "fnr"]].agg(["mean", "std"])
    summary.to_csv(os.path.join(output_dir, "cross_domain_summary.csv"))
    return full_df
