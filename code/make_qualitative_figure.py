"""Qualitative figure of the article: predictions of the six architectures.

Usage (requires the datasets and trained weights, which are not included in this repository):
    python make_qualitative_figure.py --root <folder with datasets/ and results/> --code <code folder>

Uses the saved weights only (no training). Works on GPU or CPU (CPU: a few minutes).
Output: <root>/results/figures/fig_qualitative.png  (+ fig_qualitative_selection.csv)

Images are chosen automatically:
  - for each dataset, the replicate shown is seed 42 (Instance-Corrosion v2, LIACi) or fold 0 (MaVeCoDD);
  - among test images with corrosion, the image whose IoU averaged over the six
    architectures is closest to the median ("typical") and the one closest to the
    25th percentile ("difficult");
  - for LIACi, the second row is a corrosion-free frame drawn at random (seed 0),
    to show false alarms, which dominate underwater video.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--code", required=True)
ap.add_argument("--device", default=None)
ap.add_argument("--datasets", default="instance_corrosion_v2,liaci,mavecodd")
args = ap.parse_args()

ROOT, CODE = Path(args.root).resolve(), Path(args.code).resolve()
sys.path.insert(0, str(CODE))
os.chdir(ROOT)

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from PIL import Image

import pipeline as fr
from dataset_adapters import load_binary_mask

OUT = ROOT / "results"
cfg = yaml.safe_load(open(CODE / "config.yaml", encoding="utf-8"))
device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
SIZE = cfg.get("image_size", 512)

ORDER = ["unet", "unet_r34", "deeplabv3", "fpn", "maskrcnn", "yolov8-seg"]
NAME = {"unet": "U-Net", "unet_r34": "U-Net-R34", "deeplabv3": "DeepLabV3", "fpn": "FPN",
        "maskrcnn": "Mask R-CNN", "yolov8-seg": "YOLOv8n-seg"}
DSN = {"instance_corrosion_v2": "Instance-Corrosion v2", "liaci": "LIACi", "mavecodd": "MaVeCoDD"}
REP = {"instance_corrosion_v2": "42", "liaci": "42", "mavecodd": "fold0"}
# colour-blind-safe overlay colours (Okabe-Ito): TP blue, FP orange, FN purple-pink
C_TP, C_FP, C_FN, C_GT = (0, 114, 178), (230, 159, 0), (204, 121, 167), (0, 114, 178)

M = pd.read_csv(OUT / "metrics_all.csv")
M["replicate"] = M["replicate"].astype(str)


def mask_lookup(ds, rep):
    for m in ["fpn"] + ORDER:
        sp = OUT / "runs" / f"{ds}_{m}_{rep}" / "splits.csv"
        if sp.exists():
            s = pd.read_csv(sp)
            return dict(zip(s["image"], s["mask"].fillna("")))
    raise FileNotFoundError(f"no splits.csv for {ds} {rep}")


def choose(ds, rep):
    g = M[(M.dataset == ds) & (M.replicate == rep)]
    g = g[g["path"].map(lambda x: Path(x).exists())]
    pos = g[~g.gt_empty.astype(bool)].groupby("path")["iou"].mean()
    picks = []
    for q, tag in [(0.5, "typical"), (0.25, "difficult")]:
        target = pos.quantile(q)
        p = (pos - target).abs().sort_values().index
        p = [x for x in p if x not in [a for a, _ in picks]][0]
        picks.append((p, tag))
    if ds == "liaci":
        neg = sorted(g[g.gt_empty.astype(bool)]["path"].unique())
        picks[1] = (neg[np.random.default_rng(0).integers(len(neg))], "corrosion-free")
    return picks


def load_models(ds, rep):
    objs = {}
    for m in ORDER:
        d = OUT / "runs" / f"{ds}_{m}_{rep}"
        if not (d / "summary.json").exists():
            print(f"  [skip] {d.name}: no summary.json"); continue
        s = json.load(open(d / "summary.json"))
        ck = fr.run_weights(cfg, OUT, s)
        if not Path(ck).exists():
            print(f"  [skip] {d.name}: weights not found ({ck})"); continue
        obj = fr.load_trained(m, ck, device)
        objs[m] = fr.build_predictor(m, obj, device, cfg)
    return objs


def overlay(img, pred=None, gt=None, gt_only=False):
    base = (img.astype(np.float32) * 0.55)
    out = base.copy()
    a = 0.65
    if gt_only:
        out[gt] = (1 - a) * base[gt] + a * np.array(C_GT)
        return out.clip(0, 255).astype(np.uint8)
    for sel, c in [(pred & gt, C_TP), (pred & ~gt, C_FP), (~pred & gt, C_FN)]:
        out[sel] = (1 - a) * base[sel] + a * np.array(c)
    return out.clip(0, 255).astype(np.uint8)


rows, sel_log = [], []
for ds in args.datasets.split(","):
    rep = REP[ds]
    print(f"[{ds}] replicate {rep}")
    masks = mask_lookup(ds, rep)
    preds = load_models(ds, rep)
    for path, tag in choose(ds, rep):
        frame = np.asarray(Image.open(path).convert("RGB"))
        img = np.asarray(Image.fromarray(frame).resize((SIZE, SIZE), Image.Resampling.BILINEAR))
        gt = load_binary_mask(masks.get(path, ""), SIZE, cfg["datasets"][ds].get("positive_values")) >= 0.5
        cells = [("Image", img, None), ("Ground truth", overlay(img, gt=gt, gt_only=True), None)]
        for m in ORDER:
            if m not in preds:
                cells.append((NAME[m], np.full_like(img, 255), "n/a")); continue
            with torch.no_grad():
                p = np.asarray(preds[m](frame)).astype(bool)
            if p.shape != gt.shape:
                p = np.asarray(Image.fromarray(p.astype(np.uint8) * 255).resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 0
            if gt.sum() == 0:
                txt = "false alarm" if p.any() else "no alarm"
            else:
                inter, union = (p & gt).sum(), (p | gt).sum()
                txt = f"IoU {inter / union:.2f}"
            cells.append((NAME[m], overlay(img, pred=p, gt=gt), txt))
        rows.append((ds, tag, cells))
        sel_log.append({"dataset": ds, "replicate": rep, "case": tag, "image": path})
        print(f"  {tag}: {path}")

ncol = 2 + len(ORDER)
fig, axs = plt.subplots(len(rows), ncol, figsize=(7.2, 0.93 * len(rows) + 0.35))
plt.rcParams.update({"font.size": 7})
for i, (ds, tag, cells) in enumerate(rows):
    for j, (title, im, txt) in enumerate(cells):
        ax = axs[i, j]
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
        if i == 0:
            ax.set_title(title, fontsize=7, pad=3)
        if txt:
            ax.text(0.03, 0.97, txt, transform=ax.transAxes, ha="left", va="top", fontsize=6,
                    color="black", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
    axs[i, 0].set_ylabel(f"{DSN[ds]}\n({tag})", fontsize=7)
from matplotlib.patches import Patch
fig.legend([Patch(color=np.array(c) / 255) for c in (C_TP, C_FP, C_FN)],
           ["true positive (and ground truth)", "false positive", "false negative"],
           loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.005))
fig.subplots_adjust(left=0.07, right=0.995, top=0.95, bottom=0.05, wspace=0.03, hspace=0.04)
fdir = OUT / "figures"; fdir.mkdir(parents=True, exist_ok=True)
fig.savefig(fdir / "fig_qualitative.png", dpi=400, bbox_inches="tight")
pd.DataFrame(sel_log).to_csv(fdir / "fig_qualitative_selection.csv", index=False)
print("saved", fdir / "fig_qualitative.png")
