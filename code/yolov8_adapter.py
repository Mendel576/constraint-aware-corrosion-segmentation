"""YOLOv8-seg adapter (Ultralytics).

- The replicate seed is passed to Ultralytics with `deterministic=True`.
- Same optimiser protocol as the other models (AdamW, lr0 = learning_rate,
  weight_decay, patience), configurable in config.yaml (yolo:); native YOLO
  augmentation is kept.
- Predicted masks are mapped back from the letterboxed canvas before resizing
  (see performance_benchmark.yolo_union_mask).
- Training energy is measured with NVML (EnergyMeter).
"""
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from dataset_adapters import load_binary_mask
from energy_benchmark import EnergyMeter
from metrics import binary_metrics
from performance_benchmark import yolo_union_mask


def mask_to_yolo_polygons(mask, min_area=10):
    mask = np.asarray(mask).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        contour = contour.reshape(-1, 2)
        if len(contour) < 3:
            continue
        normalized = []
        for x, y in contour:
            normalized.extend([round(float(x / w), 6), round(float(y / h), 6)])
        polygons.append(normalized)
    return polygons


def prepare_yolo_dataset_from_splits(train_pairs, val_pairs, test_pairs, output_dir,
                                     image_size=640, positive_values=None):
    output_dir = Path(output_dir)
    for split_name, pairs in [("train", train_pairs), ("val", val_pairs), ("test", test_pairs)]:
        img_out = output_dir / split_name / "images"
        lbl_out = output_dir / split_name / "labels"
        if img_out.exists():
            shutil.rmtree(img_out)
        if lbl_out.exists():
            shutil.rmtree(lbl_out)
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for idx, (ip, mp) in enumerate(pairs):
            stem = f"{idx:05d}_{Path(ip).stem}"
            dst_img = img_out / f"{stem}.jpg"
            dst_lbl = lbl_out / f"{stem}.txt"
            Image.open(ip).convert("RGB").save(dst_img)
            if str(mp).lower().endswith(".txt") and Path(mp).exists():
                shutil.copyfile(mp, dst_lbl)
            else:
                mask = load_binary_mask(mp, image_size, positive_values)
                polys = mask_to_yolo_polygons((mask > 0).astype(np.uint8))
                with open(dst_lbl, "w", encoding="utf-8") as f:
                    for poly in polys:
                        if len(poly) >= 6:
                            f.write("0 " + " ".join(map(str, poly)) + "\n")

    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {output_dir.resolve()}\n")
        f.write("train: train/images\n")
        f.write("val: val/images\n")
        f.write("test: test/images\n")
        f.write("names:\n  0: corrosion\n")
    return str(yaml_path)


def evaluate_yolo(eval_model, test_pairs, imgsz=640, conf=0.31, device=0,
                  eval_size=512, positive_values=None):
    rows = []
    for ip, mp in test_pairs:
        frame_bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        res = eval_model.predict(frame_bgr, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        pred = yolo_union_mask(res, eval_size)
        gt = load_binary_mask(mp, eval_size, positive_values) >= 0.5
        m = binary_metrics(pred, gt)
        m["path"] = str(ip)
        rows.append(m)
    return pd.DataFrame(rows)


def train_and_eval_yolov8_seg(
    train_pairs,
    val_pairs,
    test_pairs,
    work_dir,
    epochs=20,
    image_size=640,
    batch_size=8,
    device=0,
    conf_thresh=0.31,
    seed=42,
    optimizer="AdamW",
    lr0=1e-4,
    weight_decay=1e-4,
    patience=8,
    positive_values=None,
    weights="yolov8n-seg.pt",
    energy_device="cuda",
):
    from ultralytics import YOLO

    work_dir = Path(work_dir).resolve()
    data_yaml = prepare_yolo_dataset_from_splits(
        train_pairs, val_pairs, test_pairs, work_dir / "yolo_data",
        image_size=image_size, positive_values=positive_values,
    )
    model = YOLO(weights)
    t0_train = time.perf_counter()
    with EnergyMeter(energy_device) as meter:
        model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=image_size,
            batch=batch_size,
            device=device,
            task="segment",
            patience=patience,
            seed=int(seed),
            deterministic=True,
            optimizer=optimizer,
            lr0=lr0,
            weight_decay=weight_decay,
            save=True,
            plots=True,
            project=str(work_dir / "runs"),
            name="yolov8_seg",
            exist_ok=True,
            verbose=False,
        )
    train_minutes = (time.perf_counter() - t0_train) / 60.0

    best_pt = work_dir / "runs" / "yolov8_seg" / "weights" / "best.pt"
    eval_model = YOLO(str(best_pt)) if best_pt.exists() else model
    df = evaluate_yolo(eval_model, test_pairs, imgsz=image_size, conf=conf_thresh,
                       device=device, positive_values=positive_values)

    history = []
    results_csv = work_dir / "runs" / "yolov8_seg" / "results.csv"
    if results_csv.exists():
        rdf = pd.read_csv(results_csv)
        rdf.columns = [c.strip() for c in rdf.columns]
        for idx, row in rdf.iterrows():
            tr_loss = float(row.get("train/seg_loss", 0.0) + row.get("train/box_loss", 0.0))
            va_loss = float(row.get("val/seg_loss", 0.0) + row.get("val/box_loss", 0.0))
            history.append({"epoch": int(idx + 1), "train_loss": tr_loss, "val_loss": va_loss})

    stats = {
        "train_minutes": float(train_minutes),
        "epochs_run": len(history),
        "weights_path": str(best_pt if best_pt.exists() else ""),
        "_meter": meter.result,
    }
    return df, stats, history, eval_model
