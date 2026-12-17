import time
import numpy as np
import pandas as pd
import torch
import cv2
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from metrics import binary_metrics


def build_maskrcnn(pretrained=True, num_classes=2):
    """Mask R-CNN ResNet50-FPN (torchvision).

    pretrained=True : COCO weights; torchvision then uses FrozenBatchNorm2d and
                      trains only the last 3 backbone stages (conv1 + layer1
                      frozen).
    pretrained=False: identical structure (FrozenBatchNorm2d, 3 trainable
                      stages) without downloading weights, so that checkpoints
                      trained with pretrained=True load strictly.
    """
    if pretrained:
        model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
    else:
        from torchvision.models import resnet50
        from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
        from torchvision.models.detection.mask_rcnn import MaskRCNN
        from torchvision.ops import misc as misc_nn_ops
        backbone = resnet50(weights=None, norm_layer=misc_nn_ops.FrozenBatchNorm2d)
        backbone = _resnet_fpn_extractor(backbone, 3)
        model = MaskRCNN(backbone, num_classes=91)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def binary_mask_to_instances(mask, min_area=10):
    mask = np.asarray(mask).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes, masks = [], []
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        instance_mask = (labels == label).astype(np.uint8)
        ys, xs = np.where(instance_mask > 0)
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2])
        masks.append(instance_mask)
    if not boxes:
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "masks": torch.zeros((0, mask.shape[0], mask.shape[1]), dtype=torch.uint8),
        }
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.ones(len(boxes), dtype=torch.int64),
        "masks": torch.tensor(np.stack(masks), dtype=torch.uint8),
    }


def detection_collate(batch):
    return tuple(zip(*batch))


class MaskRCNNDataset:
    def __init__(self, segmentation_dataset, min_area=10):
        self.dataset = segmentation_dataset
        self.min_area = min_area

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, mask, path = self.dataset[index]
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image_01 = torch.clamp(image * std + mean, 0.0, 1.0)
        mask_np = mask.squeeze(0).numpy()
        target = binary_mask_to_instances(mask_np, min_area=self.min_area)
        target["image_id"] = torch.tensor([index])
        return image_01, target, path


def train_maskrcnn_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    steps = 0
    for images, targets, _ in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        optimizer.zero_grad(set_to_none=True)
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        losses.backward()
        optimizer.step()
        total_loss += float(losses.item())
        steps += 1
    return total_loss / max(1, steps)


@torch.no_grad()
def validation_loss_maskrcnn(model, loader, device):
    """Validation loss for Mask R-CNN.

    torchvision only returns losses in train mode. All BatchNorm layers of the
    ResNet50-FPN backbone are FrozenBatchNorm2d and the heads have no dropout,
    so train mode under no_grad changes no state and gives the true val loss.
    """
    model.train()
    total, steps = 0.0, 0
    for images, targets, _ in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        total += float(sum(l for l in loss_dict.values()).item())
        steps += 1
    return total / max(1, steps)


def train_maskrcnn(model, train_loader, val_loader, optimizer, device, epochs,
                   checkpoint_path, patience=8, log=print):
    """Train with the same selection rule as the semantic models: best
    validation loss with early stopping."""
    best_val, no_imp, history = float("inf"), 0, []
    for ep in range(epochs):
        tr = train_maskrcnn_epoch(model, train_loader, optimizer, device)
        va = validation_loss_maskrcnn(model, val_loader, device)
        history.append({"epoch": ep + 1, "train_loss": tr, "val_loss": va})
        log(f"  [maskrcnn] Epoch {ep+1:02d}/{epochs:02d} | Train={tr:.4f} | Val={va:.4f}")
        if va < best_val:
            best_val, no_imp = va, 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                log(f"  [maskrcnn] Early stopping at epoch {ep+1}")
                break
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    return history


@torch.no_grad()
def evaluate_maskrcnn(model, loader, device, score_thresh=0.31, mask_thresh=0.5):
    model.eval()
    rows = []
    latencies = []
    for images, targets, paths in loader:
        for img, tgt, path in zip(images, targets, paths):
            h, w = img.shape[-2:]
            gt_masks = tgt["masks"].numpy()
            gt_binary = (gt_masks.sum(axis=0) > 0) if len(gt_masks) > 0 else np.zeros((h, w), dtype=bool)

            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model([img.to(device)])[0]
            if device == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

            pred_binary = np.zeros((h, w), dtype=bool)
            scores = out["scores"].detach().cpu().numpy()
            masks = out["masks"].detach().cpu().numpy()
            for sc, m in zip(scores, masks):
                if sc >= score_thresh:
                    pred_binary |= (m[0] >= mask_thresh)

            m_dict = binary_metrics(pred_binary, gt_binary)
            m_dict["path"] = path
            rows.append(m_dict)

    df = pd.DataFrame(rows)
    lat_stats = {
        "latency_mean_ms": float(np.mean(latencies)) if latencies else 0.0,
        "latency_p50_ms": float(np.percentile(latencies, 50)) if latencies else 0.0,
        "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "fps": float(1000.0 / np.mean(latencies)) if latencies and np.mean(latencies) > 0 else 0.0,
    }
    return df, lat_stats
