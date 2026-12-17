import numpy as np


def classify_corrosion_scale(target_area_ratio):
    if target_area_ratio == 0:
        return "none"
    if target_area_ratio < 0.01:
        return "small"
    if target_area_ratio <= 0.05:
        return "medium"
    return "large"


def binary_metrics(pred, target, eps=1e-8):
    """Per-image pixel metrics.

    Empty ground truth: when the image contains no corrosion, the overlap
    metrics are defined by agreement:
      - GT empty and prediction empty  -> IoU = F1 = 1 (correct rejection)
      - GT empty and prediction not    -> IoU = F1 = 0 (false alarm)
    Recall / FNR are undefined (NaN) on empty-GT images and are excluded from
    their means. `gt_empty` and `false_alarm` are stored so that the analysis
    can report (i) pooled (micro) metrics, (ii) per-image metrics on images
    with corrosion only, and (iii) the false-alarm rate on corrosion-free images.
    """
    p = np.asarray(pred).astype(bool)
    t = np.asarray(target).astype(bool)
    tp = int(np.logical_and(p, t).sum())
    fp = int(np.logical_and(p, ~t).sum())
    fn = int(np.logical_and(~p, t).sum())
    tn = int(np.logical_and(~p, ~t).sum())

    gt_empty = (tp + fn) == 0
    pred_empty = (tp + fp) == 0

    if gt_empty:
        iou = 1.0 if pred_empty else 0.0
        f1 = iou
        precision = 1.0 if pred_empty else 0.0
        recall = np.nan
        fnr = np.nan
    else:
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        iou = tp / (tp + fp + fn + eps)
        fnr = fn / (fn + tp + eps)

    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    fpr = fp / (fp + tn + eps)
    pred_area = float(p.mean())
    target_area = float(t.mean())

    return {
        "iou": float(iou),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(accuracy),
        "fnr": float(fnr),
        "fpr": float(fpr),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "gt_empty": bool(gt_empty),
        "false_alarm": bool(gt_empty and not pred_empty),
        "pred_area_ratio": pred_area,
        "target_area_ratio": target_area,
        "area_ratio_error": float(abs(pred_area - target_area)),
        "corrosion_scale": classify_corrosion_scale(target_area),
    }


def pooled_metrics(df):
    """Dataset-level (micro) metrics from summed pixel counts of a run."""
    tp, fp, fn = float(df["tp"].sum()), float(df["fp"].sum()), float(df["fn"].sum())
    eps = 1e-8
    out = {
        "micro_iou": tp / (tp + fp + fn + eps),
        "micro_f1": 2 * tp / (2 * tp + fp + fn + eps),
        "micro_precision": tp / (tp + fp + eps),
        "micro_recall": tp / (tp + fn + eps),
        "n_images": int(len(df)),
    }
    if "gt_empty" in df.columns:
        empty = df[df["gt_empty"].astype(bool)]
        nonempty = df[~df["gt_empty"].astype(bool)]
        out["n_empty_gt"] = int(len(empty))
        out["false_alarm_rate"] = float(empty["false_alarm"].mean()) if len(empty) else np.nan
        out["iou_nonempty_mean"] = float(nonempty["iou"].mean()) if len(nonempty) else np.nan
        out["f1_nonempty_mean"] = float(nonempty["f1"].mean()) if len(nonempty) else np.nan
    return out
