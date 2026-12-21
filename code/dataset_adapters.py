from pathlib import Path
import random
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def stem_map(folder, valid_exts=IMG_EXTS):
    p = Path(folder)
    if not p.exists():
        raise FileNotFoundError(f"No existe la carpeta: {p}")
    return {
        f.stem: f
        for f in p.rglob("*")
        if f.is_file() and f.suffix.lower() in valid_exts
    }


def paired_paths(images, masks):
    im = stem_map(images, IMG_EXTS)
    ma = stem_map(masks, IMG_EXTS)
    keys = sorted(set(im) & set(ma))
    if not keys:
        raise ValueError(f"No se encontraron pares coincidentes en {images} y {masks}")
    return [(str(im[k]), str(ma[k])) for k in keys]


def liaci_pairs(root, image_dir="LIACi_dataset_pretty/images", mask_dir="LIACi_dataset_pretty/masks"):
    root = Path(root)
    return paired_paths(root / image_dir, root / mask_dir)


def yolo_split_pairs(root):
    root = Path(root)
    splits = {}
    for split_name in ("train", "valid", "test"):
        img_dir = root / split_name / "images"
        lbl_dir = root / split_name / "labels"
        if not img_dir.exists():
            continue
        im = stem_map(img_dir, IMG_EXTS)
        lb = stem_map(lbl_dir, {".txt"}) if lbl_dir.exists() else {}
        splits[split_name] = [
            (str(im[k]), str(lb[k]) if k in lb else "")
            for k in sorted(im.keys())
        ]
    if not splits:
        raise ValueError(f"No se encontraron carpetas train/valid/test en {root}")
    return splits


def get_pairs(cfg):
    dtype = cfg.get("type", "paired_folders")
    if dtype == "yolo_splits":
        splits = yolo_split_pairs(cfg["root"])
        return [p for s in ("train", "valid", "test") for p in splits.get(s, [])]
    if dtype == "liaci":
        return liaci_pairs(
            cfg["root"],
            cfg.get("image_dir", "LIACi_dataset_pretty/images"),
            cfg.get("mask_dir", "LIACi_dataset_pretty/masks"),
        )
    return paired_paths(cfg["images"], cfg["masks"])


def load_groups(cfg, pairs):
    """Optional group labels (e.g. inspection video / near-duplicate cluster).

    cfg["groups_csv"] must have columns `stem,group`. Images without a group
    are treated as singletons. Grouped splitting keeps every member of a group
    in the same partition, which prevents near-identical video frames from
    appearing in both training and test sets (data leakage).
    """
    gcsv = cfg.get("groups_csv")
    if not gcsv:
        return None
    if not Path(gcsv).exists():
        raise FileNotFoundError(
            f"groups_csv no encontrado: {gcsv}. Ejecute make_liaci_groups.py primero."
        )
    import csv
    with open(gcsv, "r", encoding="utf-8") as f:
        mapping = {row["stem"]: row["group"] for row in csv.DictReader(f)}
    return [mapping.get(Path(ip).stem, f"single_{Path(ip).stem}") for ip, _ in pairs]


def get_split_pairs(cfg, seed=42, fold=None):
    """Return (train, val, test) pairs.

    - yolo_splits: fixed official splits (seed only affects initialisation).
    - default: grouped random 70/15/15 split driven by `seed`.
    - cfg["cv_folds"] = k and `fold` given: grouped k-fold; the held-out fold
      is the test set and 15% of the remaining groups (seeded) form validation.
    """
    if cfg.get("type") == "yolo_splits":
        splits = yolo_split_pairs(cfg["root"])
        return splits.get("train", []), splits.get("valid", []), splits.get("test", [])
    pairs = get_pairs(cfg)
    groups = load_groups(cfg, pairs)
    k = cfg.get("cv_folds")
    if k and fold is not None:
        return kfold_split(pairs, k=int(k), fold=int(fold), seed=seed, groups=groups)
    return group_split(pairs, seed=seed, groups=groups)


def kfold_split(pairs, k=5, fold=0, seed=42, groups=None, val_ratio=0.15):
    groups = groups or [f"single_{i}" for i in range(len(pairs))]
    buckets = {}
    for pair, g in zip(pairs, groups):
        buckets.setdefault(str(g), []).append(pair)
    keys = sorted(buckets.keys())
    random.Random(1234).shuffle(keys)          # fold assignment fixed across seeds
    folds = [keys[i::k] for i in range(k)]
    test_keys = set(folds[fold])
    rest = [g for g in keys if g not in test_keys]
    random.Random(seed).shuffle(rest)
    n_val = max(1, int(round(len(rest) * val_ratio)))
    val_keys, train_keys = set(rest[:n_val]), rest[n_val:]
    train = [p for g in train_keys for p in buckets[g]]
    val = [p for g in sorted(val_keys) for p in buckets[g]]
    test = [p for g in sorted(test_keys) for p in buckets[g]]
    return train, val, test


def group_split(pairs, seed=42, ratios=(0.70, 0.15, 0.15), groups=None):
    rng = random.Random(seed)
    if groups:
        buckets = {}
        for pair, group in zip(pairs, groups):
            buckets.setdefault(str(group), []).append(pair)
        keys = sorted(buckets.keys())
        rng.shuffle(keys)
        # split by cumulative number of IMAGES (groups have unequal sizes)
        n_total = len(pairs)
        train, val, test = [], [], []
        acc = 0
        for key in keys:
            frac = acc / n_total
            if frac < ratios[0]:
                train.extend(buckets[key])
            elif frac < ratios[0] + ratios[1]:
                val.extend(buckets[key])
            else:
                test.extend(buckets[key])
            acc += len(buckets[key])
        return train, val, test
    pairs_list = list(pairs)
    rng.shuffle(pairs_list)
    n = len(pairs_list)
    a = int(n * ratios[0])
    b = int(n * sum(ratios[:2]))
    return pairs_list[:a], pairs_list[a:b], pairs_list[b:]


def rasterize_yolo_polygons(label_path, size):
    mask = np.zeros((size, size), dtype=np.float32)
    if not label_path or not Path(label_path).exists():
        return mask
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            coords = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
            pts = np.round(coords * size).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1.0)
    return mask


def load_binary_mask(mask_path, size, positive_values=None):
    if str(mask_path).lower().endswith(".txt") or mask_path == "":
        return rasterize_yolo_polygons(mask_path, size)
    mask = Image.open(mask_path).convert("L").resize(
        (size, size), Image.Resampling.NEAREST
    )
    arr = np.asarray(mask)
    if positive_values is not None:
        return np.isin(arr, positive_values).astype(np.float32)
    return (arr > 0).astype(np.float32)


class BinarySegDataset(Dataset):
    def __init__(self, pairs, size=512, augment=False, positive_values=None):
        self.pairs = pairs
        self.size = size
        self.augment = augment
        self.positive_values = positive_values

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ip, mp = self.pairs[idx]
        image = Image.open(ip).convert("RGB").resize(
            (self.size, self.size), Image.Resampling.BILINEAR
        )
        x = np.asarray(image, dtype=np.float32) / 255.0
        y = load_binary_mask(mp, self.size, self.positive_values)

        if self.augment and random.random() < 0.5:
            x = x[:, ::-1].copy()
            y = y[:, ::-1].copy()
        if self.augment and random.random() < 0.5:
            x = x[::-1].copy()
            y = y[::-1].copy()

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std

        return (
            torch.from_numpy(x.transpose(2, 0, 1)).float(),
            torch.from_numpy(y[None]).float(),
            str(ip),
        )
