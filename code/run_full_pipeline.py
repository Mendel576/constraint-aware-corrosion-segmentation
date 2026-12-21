"""run_full_pipeline.py - complete run from scratch, including explanation panels.

Uses the same stages as pipeline.py (groups -> train -> cross-domain -> robustness
-> analysis) and additionally produces qualitative and Grad-CAM panels. Results are
written to <output_dir>_full so that they never overwrite the published results.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

import pipeline as fr
from dataset_adapters import get_split_pairs, load_binary_mask
from explainability import error_map
from explainability_advanced import SegmentationGradCAM, get_target_layer_for_model
from models import build_model, logits_of
from robustness_benchmark import run_robustness_benchmark
from scientific_figures import plot_qualitative_panel, plot_robustness


def run_pipeline(config_path="config.yaml", smoke_test=False):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if cfg.get("device", "auto") == "auto" else cfg["device"]
    out = cfg.get("output_dir", "results") + "_full"
    if smoke_test:
        cfg["epochs"] = 1
        cfg["experiment"]["seeds"] = cfg["experiment"]["seeds"][:1]
        cfg["latency"].update({"n_frames": 3, "warmup": 1, "repeats": 1})
        for ds in cfg["datasets"].values():
            if ds.get("cv_folds"):
                ds["cv_folds"] = 2
        out += "_smoke"
        for ds in cfg["datasets"].values():
            if ds.get("groups_csv"):
                ds["groups_csv"] = str(Path(out) / Path(ds["groups_csv"]).name)
    full = copy.deepcopy(cfg)
    full["fix_plan"]["retrain"] = {ds: list(cfg["models"]) for ds in cfg["datasets"]}
    Path(out).mkdir(parents=True, exist_ok=True)

    fr.stage_groups(full, device, smoke_test)
    fr.stage_train(full, device, out, smoke_test, None)
    if cfg["experiment"].get("cross_domain", True):
        fr.stage_cross(full, device, out, smoke_test, None)

    primary = cfg["experiment"].get("primary_dataset", "instance_corrosion_v2")
    pcfg = cfg["datasets"][primary]
    rep, seed, fold = fr.replicates(pcfg, cfg["experiment"]["seeds"])[0]
    _, _, test_pairs = get_split_pairs(pcfg, seed=seed, fold=fold)
    if smoke_test:
        test_pairs = test_pairs[:4]
    fig_dir = Path(out) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if cfg["experiment"].get("robustness", True):
        frames = []
        for m_name in ["unet", "unet_r34", "deeplabv3", "fpn"]:
            ckpt = Path(out) / "checkpoints" / f"{primary}_{m_name}_{rep}.pt"
            if not ckpt.exists():
                continue
            m = fr.load_trained(m_name, ckpt, device)
            frames.append(run_robustness_benchmark(
                m, m_name, test_pairs, cfg.get("image_size", 512), device,
                str(Path(out) / f"robustness_{m_name}.csv"),
                corruptions=cfg["robustness"]["corruptions"], severities=cfg["robustness"]["severities"],
                positive_values=pcfg.get("positive_values")))
        if frames:
            rob = pd.concat(frames, ignore_index=True)
            rob.to_csv(Path(out) / "robustness_all.csv", index=False)
            plot_robustness(rob, output_dir=str(fig_dir))

    if cfg["experiment"].get("explainability", True):
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        size = cfg.get("image_size", 512)
        for m_name in ["unet", "unet_r34", "fpn", "deeplabv3"]:
            ckpt = Path(out) / "checkpoints" / f"{primary}_{m_name}_{rep}.pt"
            if not ckpt.exists():
                continue
            m = build_model(m_name, pretrained=False).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            m.eval()
            layer = get_target_layer_for_model(m, m_name)
            cam = SegmentationGradCAM(m, layer) if layer is not None else None
            samples = []
            for ip, mp in test_pairs[:3]:
                raw = np.asarray(Image.open(ip).convert("RGB").resize((size, size), Image.Resampling.BILINEAR))
                gt = load_binary_mask(mp, size, pcfg.get("positive_values")) >= 0.5
                x = torch.tensor(((raw / 255.0 - mean) / std).transpose(2, 0, 1), dtype=torch.float32)[None].to(device)
                with torch.no_grad():
                    pred = (torch.sigmoid(logits_of(m, x)) >= 0.5).cpu().numpy()[0, 0]
                samples.append({"title": Path(ip).stem[:14], "image": raw, "gt": gt, "pred": pred,
                                "err": error_map(pred, gt), "cam": cam.generate(x) if cam else None})
            if cam:
                cam.close()
            plot_qualitative_panel(samples, str(fig_dir / f"fig_qualitative_{m_name}.pdf"))
            del m

    fr.stage_analysis(full, out)
    print(f"\n=== full pipeline finished: {Path(out).resolve()} ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Full pipeline run")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    run_pipeline(a.config, a.smoke_test)
