"""Build near-duplicate groups for LIACi (or any frame-based dataset).

Why: LIACi's 1893 images were extracted from 17 inspection videos and many
frames are almost identical (the dataset authors flag 332 images above a 0.90
cosine-similarity cut-off). A random image-level split would place
near-identical frames in both training and test sets (leakage).
The image file names carry no video id and are not in temporal order, so the
groups are recovered from visual similarity:

  1. global image descriptor = ImageNet ResNet50 global-average-pooled
     features (or a 64-bit difference hash with --method dhash),
  2. connect every pair with cosine similarity >= --threshold (default 0.90,
     the cut-off used by the LIACi authors),
  3. connected components = groups. All frames of a group go to the same
     split (see dataset_adapters.group_split / kfold_split).

Output: CSV with columns stem,group (+ group_size), and a short report.
Calibration (used in the study): --target-groups 1561 chooses the threshold whose
number of groups is closest to the 1561 non-redundant images recommended by
the LIACi authors, with the largest group capped at 10% of the images.

Usage (from the repository root):
  python code/make_liaci_groups.py --images datasets/LIACi/LIACi_dataset_pretty/images \
      --out results/liaci_groups.csv --target-groups 1561
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXTS)


def resnet_features(paths, device="cuda", batch=32):
    import torch
    from torchvision.models import resnet50, ResNet50_Weights
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    tf = weights.transforms()
    feats = []
    with torch.inference_mode():
        for i in range(0, len(paths), batch):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + batch]]).to(device)
            feats.append(model(x).float().cpu().numpy())
    f = np.concatenate(feats)
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)


def dhash_features(paths, size=8):
    bits = []
    for p in paths:
        g = np.asarray(Image.open(p).convert("L").resize((size + 1, size), Image.Resampling.BILINEAR), dtype=np.int16)
        bits.append((g[:, 1:] > g[:, :-1]).ravel())
    b = np.array(bits, dtype=np.float32) * 2 - 1           # +/-1 vectors
    return b / np.sqrt(b.shape[1])                         # cosine = 1 - 2*hamming/64


def connected_components(sim, threshold):
    n = sim.shape[0]
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ii, jj = np.where(np.triu(sim >= threshold, k=1))
    for i, j in zip(ii, jj):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    return [find(i) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--method", choices=["resnet", "dhash"], default="resnet")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--target-groups", type=int, default=None,
                    help="calibrate the threshold so that the number of groups is as close as possible "
                         "to this value (LIACi authors keep 1561 of 1893 images -> 1561)")
    ap.add_argument("--max-group-fraction", type=float, default=0.10,
                    help="cap on the largest group (similarity chaining) during calibration")
    args = ap.parse_args()

    paths = list_images(args.images)
    if not paths:
        raise SystemExit(f"No images in {args.images}")
    if args.method == "resnet":
        import torch
        device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
        feats = resnet_features(paths, device=device)
    else:
        feats = dhash_features(paths)
    sim = feats @ feats.T
    if args.target_groups:
        # grid search: number of groups closest to the target, subject to the
        # largest group holding at most --max-group-fraction of the images
        best = None
        for thr in np.arange(0.70, 0.9951, 0.0025):
            r = connected_components(sim, float(thr))
            sizes = np.bincount(np.unique(r, return_inverse=True)[1])
            n, largest = len(sizes), sizes.max() / len(r)
            if largest > args.max_group_fraction:
                continue
            score = abs(n - args.target_groups)
            if best is None or score < best[0]:
                best = (score, float(round(thr, 4)), n, largest)
        if best is None:
            raise SystemExit("no threshold satisfies the group-size cap")
        args.threshold = best[1]
        print(f"calibrated threshold={best[1]} groups={best[2]} (target {args.target_groups}) "
              f"largest={best[3]:.1%}")
    roots = connected_components(sim, args.threshold)
    df = pd.DataFrame({"stem": [p.stem for p in paths], "group": [f"g{r:05d}" for r in roots]})
    df["group_size"] = df.groupby("group")["stem"].transform("size")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    sizes = df.groupby("group").size().sort_values(ascending=False)
    import json
    with open(Path(args.out).with_suffix(".info.json"), "w") as f:
        json.dump({"threshold": args.threshold, "method": args.method, "target_groups": args.target_groups,
                   "n_images": int(len(df)), "n_groups": int(len(sizes)),
                   "largest_group_fraction": float(sizes.iloc[0] / len(df))}, f, indent=2)
    largest = sizes.iloc[0] / len(df)
    print(f"images={len(df)} groups={len(sizes)} singletons={(sizes == 1).sum()} "
          f"largest_group={sizes.iloc[0]} ({largest:.1%}) threshold={args.threshold} method={args.method}")
    print("top group sizes:", sizes.head(10).tolist())
    if largest > 0.15:
        print("WARNING: one group holds >15% of the images (similarity chaining). "
              "Increase --threshold (e.g. 0.93-0.95) to obtain a usable 70/15/15 split.")


if __name__ == "__main__":
    main()
