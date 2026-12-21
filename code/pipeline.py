"""pipeline.py - training, measurement and decision analysis for the study.

Stages (run all, or pick with --stages):
  groups   build the LIACi near-duplicate groups (make_liaci_groups.py) if missing
  train    train every architecture on every dataset and replicate listed in
           fix_plan.retrain (seeded splits, early stopping, NVML training energy)
           and measure it with the unified end-to-end latency protocol
  cross    cross-domain evaluation of every trained model on the other datasets
  robust   image-corruption robustness on the primary dataset
  analysis merge per-run files, pooled metrics, Friedman/Wilcoxon-Holm tests,
           Pareto sets, requirement profiles, threshold sweeps and the decision
           analysis (decision_analysis.py)

The pipeline is resumable: every finished run writes runs/<dataset>_<model>_<rep>/done.json
and is skipped on the next call. The analysis stage also runs from the published
per-run files (summary.json, metrics.csv) without the datasets.

Examples (from the repository root)
  python code/pipeline.py --config code/config.yaml
  python code/pipeline.py --config code/config.yaml --stages analysis
  python code/pipeline.py --config code/config.yaml --stages train --only liaci
  python code/pipeline.py --config code/config.yaml --smoke-test   # 1 epoch, tiny subsets
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from analysis import ensure_metric_columns, run_statistical_analysis
from training import seed_all, train_and_eval_semantic_model, train_epoch, composite_loss
from dataset_adapters import BinarySegDataset, get_split_pairs, load_binary_mask
from energy_benchmark import EnergyMeter, energy_summary
from maskrcnn_adapter import (MaskRCNNDataset, build_maskrcnn, detection_collate,
                              evaluate_maskrcnn, train_maskrcnn)
from metrics import binary_metrics
from models import build_model
from pareto_analysis import analyze_pareto
from performance_benchmark import (MaskRCNNPredictor, SemanticPredictor, YOLOPredictor,
                                   benchmark_predictor, count_parameters, environment_info,
                                   load_frames)
from scenario_recommendation import (generate_scenario_recommendations, scenarios_from_config,
                                     sensitivity_sweep)

SEMANTIC = ("unet", "unet_r34", "deeplabv3", "fpn")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def replicates(ds_cfg, seeds):
    """[(replicate_id, seed, fold)] - seeds for normal datasets, folds for k-fold."""
    k = ds_cfg.get("cv_folds")
    if k:
        return [(f"fold{f}", seeds[0] + f, f) for f in range(int(k))]
    return [(str(s), s, None) for s in seeds]


def run_dir(out, ds, model, rep):
    return Path(out) / "runs" / f"{ds}_{model}_{rep}"


def is_done(d):
    return (d / "done.json").exists()


def write_run(d, metrics_df, summary, history=None):
    d.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(d / "metrics.csv", index=False)
    if history:
        pd.DataFrame(history).to_csv(d / "history.csv", index=False)
    clean = {k: (v if not isinstance(v, (np.floating, np.integer)) else v.item())
             for k, v in summary.items() if not k.startswith("_")}
    with open(d / "summary.json", "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, default=str)
    with open(d / "done.json", "w", encoding="utf-8") as f:
        json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S")}, f)


def save_raw_and_splits(d, lat, splits=None):
    """Keep raw per-frame latencies (any statistic can be recomputed later
    without re-running) and the exact split file lists (reproducibility)."""
    d.mkdir(parents=True, exist_ok=True)
    e2e, mo = lat.pop("_raw_e2e_ms", []), lat.pop("_raw_model_ms", [])
    n = max(len(e2e), len(mo))
    pd.DataFrame({"e2e_ms": e2e + [np.nan] * (n - len(e2e)),
                  "model_ms": mo + [np.nan] * (n - len(mo))}).to_csv(d / "latency_raw.csv", index=False)
    if splits:
        rows = [{"split": name, "image": str(ip), "mask": str(mp)}
                for name, pairs in splits.items() for ip, mp in pairs]
        pd.DataFrame(rows).to_csv(d / "splits.csv", index=False)


def load_yolo(path):
    from ultralytics import YOLO
    return YOLO(str(path))


def build_predictor(model_name, obj, device, cfg):
    out = cfg.get("image_size", 512)
    if model_name in SEMANTIC:
        return SemanticPredictor(obj, device, input_size=out, out_size=out, threshold=cfg.get("threshold", 0.5))
    if model_name == "maskrcnn":
        mc = cfg.get("maskrcnn", {})
        return MaskRCNNPredictor(obj, device, input_size=out, out_size=out,
                                 score_thresh=mc.get("score_thresh", 0.31), mask_thresh=mc.get("mask_thresh", 0.5))
    if model_name == "yolov8-seg":
        yc = cfg.get("yolo", {})
        return YOLOPredictor(obj, device, imgsz=yc.get("imgsz", 640), out_size=out, conf=yc.get("conf", 0.31))
    raise ValueError(model_name)


def load_trained(model_name, ckpt, device):
    if model_name in SEMANTIC:
        m = build_model(model_name, pretrained=False)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        return m.to(device).eval()
    if model_name == "maskrcnn":
        m = build_maskrcnn(pretrained=False)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        return m.to(device).eval()
    return load_yolo(ckpt)


def measure_latency(model_name, obj, test_pairs, device, cfg):
    lc = cfg.get("latency", {})
    frames = load_frames(test_pairs, lc.get("n_frames", 100))
    pred = build_predictor(model_name, obj, device, cfg)
    res = benchmark_predictor(pred, frames, device, warmup=lc.get("warmup", 20),
                              repeats=lc.get("repeats", 3), energy_meter_cls=EnergyMeter)
    params = count_parameters(obj.model if model_name == "yolov8-seg" else obj)
    return {**res, "params": params}


def evaluate_with_predictor(predictor, pairs, out_size, positive_values=None):
    rows = []
    for ip, mp in pairs:
        frame = np.asarray(Image.open(ip).convert("RGB"))
        with torch.inference_mode():
            pred = predictor(frame)
        gt = load_binary_mask(mp, out_size, positive_values) >= 0.5
        m = binary_metrics(pred, gt)
        m["path"] = str(ip)
        rows.append(m)
    return pd.DataFrame(rows)


def smoke_cut(tr, va, te, smoke):
    return (tr[:8], va[:4], te[:4]) if smoke else (tr, va, te)


# --------------------------------------------------------------------------- #
# stage: groups
# --------------------------------------------------------------------------- #
def groups_ok(ds, smoke=False):
    """True if the groups file on disk is the one the config asks for."""
    g = ds.get("groups_csv")
    if not g or not Path(g).exists():
        return False
    target = ds.get("groups_target")
    if not target or smoke:
        return True
    info = Path(g).with_suffix(".info.json")
    if not info.exists():
        return False
    meta = json.load(open(info))
    return meta.get("target_groups") == target and meta.get("method") == "resnet"


def stage_groups(cfg, device, smoke):
    """Build near-duplicate groups; if one group is too large (similarity
    chaining makes a 70/15/15 split impossible) raise the threshold
    automatically, so the run can proceed unattended."""
    import subprocess, sys
    for name, ds in cfg["datasets"].items():
        g = ds.get("groups_csv")
        if not g:
            continue
        if Path(g).exists():
            if groups_ok(ds, smoke):
                continue
            stamp = time.strftime("%Y%m%d_%H%M%S")
            Path(g).rename(Path(g).with_name(Path(g).stem + f"_old_{stamp}.csv"))
            info = Path(g).with_suffix(".info.json")
            if info.exists():
                info.rename(info.with_name(info.stem + f"_old_{stamp}.json"))
            print(f"[groups] {g} is not the calibrated grouping -> archived, rebuilding")
        thr = float(ds.get("groups_threshold", 0.90))
        method = "dhash" if smoke else "resnet"
        while True:
            print(f"[groups] building {g} (threshold={thr:.2f})")
            cmd = [sys.executable, str(Path(__file__).resolve().parent / "make_liaci_groups.py"),
                   "--images", ds["images"], "--out", g, "--threshold", f"{thr:.2f}",
                   "--method", method, "--device", device]
            if ds.get("groups_target") and not smoke:
                cmd += ["--target-groups", str(ds["groups_target"])]
            subprocess.run(cmd, check=True)
            if ds.get("groups_target") and not smoke:
                print(f"[groups] calibrated to {ds['groups_target']} groups (see {Path(g).with_suffix('.info.json')})")
                break
            sizes = pd.read_csv(g).groupby("group").size()
            largest = sizes.max() / sizes.sum()
            if largest <= 0.15 or thr >= 0.98:
                with open(Path(g).with_suffix(".info.json"), "w") as f:
                    json.dump({"threshold": thr, "method": method, "n_groups": int(len(sizes)),
                               "largest_group_fraction": float(largest)}, f, indent=2)
                print(f"[groups] final threshold={thr:.2f}, largest group={largest:.1%}")
                break
            thr = round(thr + 0.02, 2)


# --------------------------------------------------------------------------- #
# stage: train
# --------------------------------------------------------------------------- #
def train_one(cfg, device, out, ds_name, ds_cfg, m, rep, seed, fold, smoke):
    d = run_dir(out, ds_name, m, rep)
    if is_done(d):
        print(f"[train] skip {d.name}"); return
    print(f"\n[train] {d.name}")
    d.mkdir(parents=True, exist_ok=True)
    gci, pue = cfg.get("grid_carbon_intensity_g_per_kwh", 320.0), cfg.get("pue", 1.0)
    pv = ds_cfg.get("positive_values")
    size = cfg.get("image_size", 512)
    if ds_cfg.get("groups_csv") and not groups_ok(ds_cfg, smoke):
        raise RuntimeError(f"{ds_name}: groups file {ds_cfg['groups_csv']} is not the calibrated grouping "
                           f"(target {ds_cfg.get('groups_target')}). Run the 'groups' stage first.")
    tr, va, te = smoke_cut(*get_split_pairs(ds_cfg, seed=seed, fold=fold), smoke)
    if ds_cfg.get("groups_csv"):
        gi = Path(ds_cfg["groups_csv"]).with_suffix(".info.json")
        if gi.exists():
            print(f"  groups: {json.load(open(gi))}")
    seed_all(seed)
    cfg["_run_seed"] = seed
    ckpt_dir = Path(out) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / f"{ds_name}_{m}_{rep}.pt"
    history = []

    if m in SEMANTIC:
        train_ds = BinarySegDataset(tr, size=size, augment=True, positive_values=pv)
        val_ds = BinarySegDataset(va, size=size, augment=False, positive_values=pv)
        test_ds = BinarySegDataset(te, size=size, augment=False, positive_values=pv)
        model, mdf, stats, history = train_and_eval_semantic_model(m, train_ds, val_ds, test_ds, cfg, device, str(ckpt))
        obj = model
    elif m == "maskrcnn":
        mc = cfg.get("maskrcnn", {})
        train_ds = MaskRCNNDataset(BinarySegDataset(tr, size=size, augment=True, positive_values=pv))
        val_ds = MaskRCNNDataset(BinarySegDataset(va, size=size, augment=False, positive_values=pv))
        test_ds = MaskRCNNDataset(BinarySegDataset(te, size=size, augment=False, positive_values=pv))
        g = torch.Generator(); g.manual_seed(seed)
        trl = DataLoader(train_ds, batch_size=mc.get("batch_size", 2), shuffle=True,
                         collate_fn=detection_collate, generator=g)
        val = DataLoader(val_ds, batch_size=mc.get("batch_size", 2), shuffle=False, collate_fn=detection_collate)
        tel = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=detection_collate)
        obj = build_maskrcnn(pretrained=cfg["training"].get("pretrained", True)).to(device)
        opt = torch.optim.AdamW(obj.parameters(), lr=cfg.get("learning_rate", 1e-4),
                                weight_decay=cfg["training"].get("weight_decay", 1e-4))
        t0 = time.perf_counter()
        with EnergyMeter(device) as meter:
            history = train_maskrcnn(obj, trl, val, opt, device, cfg.get("epochs", 20), str(ckpt),
                                     patience=cfg["training"].get("patience", 8))
        mdf, _ = evaluate_maskrcnn(obj, tel, device, score_thresh=mc.get("score_thresh", 0.31),
                                   mask_thresh=mc.get("mask_thresh", 0.5))
        stats = {"train_minutes": (time.perf_counter() - t0) / 60.0, "epochs_run": len(history),
                 "_meter": meter.result}
    elif m == "yolov8-seg":
        from yolov8_adapter import train_and_eval_yolov8_seg
        yc = cfg.get("yolo", {})
        mdf, stats, history, obj = train_and_eval_yolov8_seg(
            tr, va, te, work_dir=Path(out) / f"yolo_{ds_name}_{rep}",
            epochs=cfg.get("epochs", 20), image_size=yc.get("imgsz", 640),
            batch_size=yc.get("batch_size", 8), device=0 if device == "cuda" else "cpu",
            conf_thresh=yc.get("conf", 0.31), seed=seed, optimizer=yc.get("optimizer", "AdamW"),
            lr0=yc.get("lr0") or cfg.get("learning_rate", 1e-4),
            weight_decay=cfg["training"].get("weight_decay", 1e-4),
            patience=cfg["training"].get("patience", 8), positive_values=pv,
            weights=yc.get("weights", "yolov8n-seg.pt"), energy_device=device)
    else:
        raise ValueError(m)

    lat = measure_latency(m, obj, te, device, cfg)
    save_raw_and_splits(d, lat, {"train": tr, "val": va, "test": te})
    meter_res = stats.pop("_meter", {})
    summ = {"dataset": ds_name, "model": m, "replicate": rep, "seed": seed, "fold": fold,
            "source": "trained", "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            **stats, **energy_summary(meter_res, gci, pue, "train"), **lat}
    for h in history:
        h.update({"dataset": ds_name, "model": m, "replicate": rep})
    mdf["dataset"], mdf["model"], mdf["seed"], mdf["replicate"] = ds_name, m, seed, rep
    write_run(d, mdf, summ, history)
    del obj
    if device == "cuda":
        torch.cuda.empty_cache()


def stage_train(cfg, device, out, smoke, only):
    seeds = cfg["experiment"]["seeds"]
    for ds_name, models in cfg["fix_plan"].get("retrain", {}).items():
        if only and ds_name not in only:
            continue
        ds_cfg = cfg["datasets"][ds_name]
        for rep, seed, fold in replicates(ds_cfg, seeds):
            for m in models:
                try:
                    train_one(cfg, device, out, ds_name, ds_cfg, m, rep, seed, fold, smoke)
                except Exception:
                    traceback.print_exc()
                    print(f"[train] FAILED {ds_name}_{m}_{rep} - continuing")


# --------------------------------------------------------------------------- #
# stage: cross-domain
# --------------------------------------------------------------------------- #
def target_pairs(ds_cfg, seeds, smoke):
    """Unseen target images: test split of the first seed, or the full dataset for k-fold."""
    if ds_cfg.get("cv_folds"):
        from dataset_adapters import get_pairs
        te = get_pairs(ds_cfg)
    else:
        _, _, te = get_split_pairs(ds_cfg, seed=seeds[0])
    return te[:4] if smoke else te


def stage_cross(cfg, device, out, smoke, only):
    seeds = cfg["experiment"]["seeds"]
    rows = []
    out_csv = Path(out) / "cross_domain" / "cross_domain_all.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    targets = {n: target_pairs(c, seeds, smoke) for n, c in cfg["datasets"].items()}
    for d in sorted((Path(out) / "runs").glob("*/done.json")):
        s = json.load(open(d.parent / "summary.json"))
        src, m, rep = s["dataset"], s["model"], s["replicate"]
        if only and src not in only:
            continue
        ck = run_weights(cfg, out, s)
        if not ck.exists():
            print(f"[cross] missing weights for {d.parent.name}"); continue
        print(f"[cross] {d.parent.name}")
        obj = load_trained(m, ck, device)
        pred = build_predictor(m, obj, device, cfg)
        for tgt, pairs in targets.items():
            if tgt == src:
                continue
            df = evaluate_with_predictor(pred, pairs, cfg.get("image_size", 512),
                                         cfg["datasets"][tgt].get("positive_values"))
            df["source_dataset"], df["target_dataset"], df["model"], df["replicate"] = src, tgt, m, rep
            rows.append(df)
        del obj, pred
        if device == "cuda":
            torch.cuda.empty_cache()
    if rows:
        full = pd.concat(rows, ignore_index=True)
        full.to_csv(out_csv, index=False)
        from metrics import pooled_metrics
        summ = [{"source_dataset": a, "target_dataset": b, "model": c, "replicate": r, **pooled_metrics(g)}
                for (a, b, c, r), g in full.groupby(["source_dataset", "target_dataset", "model", "replicate"])]
        sdf = pd.DataFrame(summ)
        sdf.to_csv(out_csv.parent / "cross_domain_runs.csv", index=False)
        sdf.groupby(["source_dataset", "target_dataset", "model"])[["micro_iou", "micro_f1", "false_alarm_rate"]] \
           .agg(["mean", "std"]).to_csv(out_csv.parent / "cross_domain_summary.csv")



# --------------------------------------------------------------------------- #
# stage: robustness (all architectures, primary dataset, every replicate)
# --------------------------------------------------------------------------- #
def run_weights(cfg, out, s):
    src, m, rep = s["dataset"], s["model"], s["replicate"]
    if m == "yolov8-seg":
        return Path(s.get("weights_path", ""))
    return Path(out) / "checkpoints" / f"{src}_{m}_{rep}.pt"


def stage_robust(cfg, device, out, smoke):
    """Image corruptions applied to the native frame before the model's own
    pre-processing (same predictors as the latency protocol). Severity 0 is
    the clean reference, so the drop is computed within the same pipeline."""
    from robustness import corrupt
    primary = cfg["experiment"].get("primary_dataset", "instance_corrosion_v2")
    rc = cfg.get("robustness", {})
    corrs = rc.get("corruptions", ["brightness", "contrast", "blur", "noise", "jpeg", "downsample"])
    sevs = [0.0] + list(rc.get("severities", [0.15, 0.30]))
    pv = cfg["datasets"][primary].get("positive_values")
    size = cfg.get("image_size", 512)
    rdir = Path(out) / "robustness"
    rdir.mkdir(parents=True, exist_ok=True)
    for dn in sorted((Path(out) / "runs").glob(f"{primary}_*/done.json")):
        s = json.load(open(dn.parent / "summary.json"))
        if s["dataset"] != primary:
            continue
        out_csv = rdir / f"{dn.parent.name}.csv"
        if out_csv.exists():
            print(f"[robust] skip {dn.parent.name}"); continue
        ck = run_weights(cfg, out, s)
        if not ck.exists():
            print(f"[robust] missing weights for {dn.parent.name}"); continue
        print(f"[robust] {dn.parent.name}")
        sp = dn.parent / "splits.csv"
        te = ([(r.image, r.mask) for r in pd.read_csv(sp).query("split == 'test'").itertuples()]
              if sp.exists() else get_split_pairs(cfg["datasets"][primary], seed=s["seed"], fold=s.get("fold"))[2])
        if smoke:
            te = te[:3]
        obj = load_trained(s["model"], ck, device)
        pred = build_predictor(s["model"], obj, device, cfg)
        rows = []
        for ip, mp in te:
            frame = np.asarray(Image.open(ip).convert("RGB"))
            gt = load_binary_mask(mp, size, pv) >= 0.5
            for c in corrs:
                for sev in sevs:
                    if sev == 0.0 and c != corrs[0]:
                        continue
                    x = frame if sev == 0.0 else corrupt(frame, c, sev)
                    with torch.inference_mode():
                        p = pred(x)
                    r = binary_metrics(p, gt)
                    r.update(path=str(ip), corruption="clean" if sev == 0.0 else c, severity=sev,
                             model=s["model"], replicate=s["replicate"], dataset=primary)
                    rows.append(r)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        del obj, pred
        if device == "cuda":
            torch.cuda.empty_cache()


def robustness_summary(out):
    from metrics import pooled_metrics
    files = sorted((Path(out) / "robustness").glob("*.csv"))
    files = [f for f in files if not f.name.startswith("robustness_")]
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    rows = [{"model": m, "replicate": r, "corruption": c, "severity": sv, **pooled_metrics(g)}
            for (m, r, c, sv), g in df.groupby(["model", "replicate", "corruption", "severity"])]
    runs = pd.DataFrame(rows)
    clean = runs[runs.corruption == "clean"][["model", "replicate", "micro_iou"]].rename(
        columns={"micro_iou": "clean_iou"})
    runs = runs.merge(clean, on=["model", "replicate"])
    runs["iou_drop_rel"] = 1.0 - runs["micro_iou"] / runs["clean_iou"].clip(lower=1e-9)
    runs.to_csv(Path(out) / "robustness" / "robustness_runs.csv", index=False)
    corr = runs[runs.corruption != "clean"]
    per_model = corr.groupby(["model", "replicate"])["iou_drop_rel"].mean().groupby("model").agg(["mean", "std"])
    per_model.columns = ["robust_iou_drop_mean", "robust_iou_drop_std"]
    per_model.to_csv(Path(out) / "robustness" / "robustness_summary.csv")
    return per_model


# --------------------------------------------------------------------------- #
# stage: analysis
# --------------------------------------------------------------------------- #
def stage_analysis(cfg, out):
    out = Path(out)
    runs = sorted((out / "runs").glob("*/done.json"))
    if not runs:  # runs stored without done.json markers
        runs = sorted((out / "runs").glob("*/summary.json"))
    if not runs:
        print("[analysis] no finished runs"); return
    metrics, summaries, hist = [], [], []
    for d in runs:
        mdf = pd.read_csv(d.parent / "metrics.csv")
        s = json.load(open(d.parent / "summary.json"))
        for k in ("dataset", "model", "replicate"):
            mdf[k] = s[k]
        metrics.append(mdf)
        summaries.append(s)
        if (d.parent / "history.csv").exists():
            hist.append(pd.read_csv(d.parent / "history.csv"))
    mall = pd.concat(metrics, ignore_index=True)
    mall["seed"] = mall["replicate"]                # analysis replicate column
    mall.to_csv(out / "metrics_all.csv", index=False)
    eff = pd.DataFrame(summaries)
    eff.to_csv(out / "efficiency.csv", index=False)
    if hist:
        pd.concat(hist, ignore_index=True).to_csv(out / "training_history.csv", index=False)

    runs_df, run_summ = run_statistical_analysis(str(out / "metrics_all.csv"), str(out / "analysis"))

    eff_cols = [c for c in ["train_minutes", "train_energy_kwh", "train_co2_g", "e2e_mean_ms", "e2e_p50_ms",
                            "e2e_p95_ms", "e2e_fps", "model_mean_ms", "model_p95_ms",
                            "e2e_energy_per_frame_j", "params"] if c in eff.columns]
    eff_mean = eff.groupby(["dataset", "model"])[eff_cols].mean()
    eff_sd = eff.groupby(["dataset", "model"])[eff_cols].std().add_suffix("_sd")
    q = run_summ.set_index(["dataset", "model"])
    master = q.join(eff_mean).join(eff_sd).reset_index()
    # convenient un-suffixed names for selection / Pareto
    for c in ["micro_iou", "micro_f1", "micro_recall", "micro_precision", "false_alarm_rate"]:
        if f"{c}_mean" in master.columns:
            master[c] = master[f"{c}_mean"]
    # quality relative to the best architecture of the same domain
    for c in ["micro_iou", "micro_recall"]:
        if c in master.columns:
            master[f"{c}_rel"] = master[c] / master.groupby("dataset")[c].transform("max")
    rob = robustness_summary(out)
    if rob is not None:
        primary = cfg["experiment"].get("primary_dataset", "instance_corrosion_v2")
        rob = rob.reset_index()
        rob["dataset"] = primary
        master = master.merge(rob, on=["dataset", "model"], how="left")
    master.to_csv(out / "model_summary.csv", index=False)

    rep_dir = out / "reports"
    rep_dir.mkdir(exist_ok=True)
    scen = scenarios_from_config(cfg)
    lat_grid = cfg.get("latency", {}).get("sweep_grid_ms", [10, 16.7, 20, 25, 33.3, 50, 75, 100])
    for ds, sub in master.groupby("dataset"):
        sc_ds = scenarios_for_dataset(scen, ds)
        analyze_pareto(sub, str(rep_dir / f"pareto_{ds}.csv"))
        generate_scenario_recommendations(sub, str(rep_dir / f"scenarios_{ds}.csv"), sc_ds)
        sensitivity_sweep(sub, str(rep_dir / f"selection_sensitivity_rel_{ds}.csv"),
                          quality_col="micro_iou_rel", latency_grid=lat_grid,
                          quality_grid=[0.80, 0.85, 0.90, 0.95, 0.97, 1.0])
        sensitivity_sweep(sub, str(rep_dir / f"selection_sensitivity_abs_{ds}.csv"),
                          latency_grid=lat_grid,
                          quality_grid=[0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80])
    try:
        data_stats(cfg, out)
    except Exception as e:  # datasets not available: analysis from the stored per-run files
        print(f"[analysis] dataset statistics skipped: {e}")
    plot_pareto_front(master, out / "figures")
    try:
        from decision_analysis import run_decision_analysis
        run_decision_analysis(out, scen, fitness_min_iou=cfg.get("fitness_min_iou", 0.50),
                              dataset_order=cfg.get("decision_dataset_order"))
    except Exception:
        traceback.print_exc()
    with open(out / "environment.json", "w") as f:
        json.dump(environment_info("cuda" if torch.cuda.is_available() else "cpu"), f, indent=2)
    print(f"[analysis] {len(runs)} runs -> {out}")


def scenarios_for_dataset(scen, ds):
    return {k: v for k, v in scen.items() if v.get("apply_to", "all") == "all" or ds in v.get("apply_to", [])}


def data_stats(cfg, out):
    """Dataset descriptors and split integrity check.

    - images, % without corrosion, corrosion area, connected components per
      image (how fragmented the masks are -> instance vs semantic formulation)
    - for grouped datasets: number of near-duplicate groups spanning more than
      one split in every run (must be 0)."""
    import cv2
    out = Path(out)
    rows = []
    for name, ds in cfg["datasets"].items():
        from dataset_adapters import get_pairs
        if ds.get("type") == "yolo_splits":
            tr, va, te = get_split_pairs(ds)
            pairs = tr + va + te
        else:
            pairs = get_pairs(ds)
        comps, areas, empty = [], [], 0
        for _, mp in pairs:
            m = (load_binary_mask(mp, cfg.get("image_size", 512), ds.get("positive_values")) >= 0.5).astype(np.uint8)
            if m.sum() == 0:
                empty += 1
                continue
            n, _ = cv2.connectedComponents(m)
            comps.append(n - 1)
            areas.append(float(m.mean()))
        rows.append({"dataset": name, "n_images": len(pairs), "pct_without_corrosion": 100.0 * empty / max(1, len(pairs)),
                     "corrosion_area_pct_mean": 100.0 * float(np.mean(areas)) if areas else np.nan,
                     "components_per_image_mean": float(np.mean(comps)) if comps else np.nan,
                     "components_per_image_median": float(np.median(comps)) if comps else np.nan})
    pd.DataFrame(rows).to_csv(out / "dataset_statistics.csv", index=False)
    chk = []
    for name, ds in cfg["datasets"].items():
        g = ds.get("groups_csv")
        if not g or not Path(g).exists():
            continue
        mp = dict(pd.read_csv(g)[["stem", "group"]].values)
        for sp in sorted((out / "runs").glob(f"{name}_*/splits.csv")):
            d = pd.read_csv(sp)
            d["g"] = [mp.get(Path(p).stem, Path(p).stem) for p in d["image"]]
            chk.append({"run": sp.parent.name, "groups_spanning_splits": int((d.groupby("g")["split"].nunique() > 1).sum())})
    if chk:
        pd.DataFrame(chk).to_csv(out / "split_integrity_check.csv", index=False)


def plot_pareto_front(master, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ds, sub in master.groupby("dataset"):
        sub = analyze_pareto(sub, str(fig_dir / f"_tmp_{ds}.csv"))
        (fig_dir / f"_tmp_{ds}.csv").unlink(missing_ok=True)
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        co2 = sub["train_co2_g"].fillna(sub["train_co2_g"].median() if sub["train_co2_g"].notna().any() else 10)
        size = 60 + 600 * (co2 - co2.min()) / max(co2.max() - co2.min(), 1e-9)
        for (_, r), s in zip(sub.iterrows(), size):
            ax.errorbar(r["e2e_p95_ms"], r["micro_iou"], yerr=r.get("micro_iou_std", 0) or 0,
                        fmt="none", ecolor="gray", alpha=0.6)
            ax.scatter(r["e2e_p95_ms"], r["micro_iou"], s=s, edgecolor="black",
                       marker="o" if r["pareto_efficient"] else "s",
                       color="#1f77b4" if r["pareto_efficient"] else "#bbbbbb", zorder=3)
            ax.annotate(r["model"], (r["e2e_p95_ms"], r["micro_iou"]), xytext=(6, 4),
                        textcoords="offset points", fontsize=9)
        ax.set_xlabel("End-to-end latency p95 (ms)")
        ax.set_ylabel("Pooled IoU")
        ax.set_title(f"{ds}: quality vs latency (marker size = training CO$_2$; blue = Pareto-efficient)", fontsize=9)
        ax.grid(alpha=0.3, linestyle="--")
        fig.tight_layout()
        fig.savefig(fig_dir / f"fig_pareto_{ds}.pdf", dpi=300)
        plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--stages", nargs="+", default=["groups", "train", "cross", "robust", "analysis"],
                    choices=["groups", "train", "cross", "robust", "analysis"])
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these datasets")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if cfg.get("device", "auto") == "auto" else cfg["device"]
    out = cfg.get("output_dir", "results")
    if args.smoke_test:
        cfg["epochs"] = 1
        cfg["experiment"]["seeds"] = cfg["experiment"]["seeds"][:1]
        cfg["latency"].update({"n_frames": 3, "warmup": 1, "repeats": 1})
        for ds in cfg["datasets"].values():
            if ds.get("cv_folds"):
                ds["cv_folds"] = 2
        out = out + "_smoke"
        for ds in cfg["datasets"].values():
            if ds.get("groups_csv"):
                ds["groups_csv"] = str(Path(out) / Path(ds["groups_csv"]).name)
    print(f"device={device} out={out} stages={args.stages}")
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "config_used.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    if "groups" in args.stages:
        stage_groups(cfg, device, args.smoke_test)
    if "train" in args.stages:
        stage_train(cfg, device, out, args.smoke_test, args.only)
    if "cross" in args.stages and cfg["fix_plan"].get("cross_domain", True):
        stage_cross(cfg, device, out, args.smoke_test, args.only)
    if "robust" in args.stages and cfg["experiment"].get("robustness", True):
        stage_robust(cfg, device, out, args.smoke_test)
    if "analysis" in args.stages:
        stage_analysis(cfg, out)


if __name__ == "__main__":
    main()
