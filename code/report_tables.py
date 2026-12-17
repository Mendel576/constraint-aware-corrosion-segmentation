import pandas as pd
from pathlib import Path


def generate_report_tables(metrics_csv, summary_csv, output_dir="outputs/reports"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(metrics_csv)

    comp = df.groupby(["dataset", "model"]).agg({
        "iou": ["mean", "std"],
        "f1": ["mean", "std"],
        "precision": ["mean", "std"],
        "recall": ["mean", "std"],
        "accuracy": ["mean", "std"],
        "fnr": ["mean", "std"],
        "fpr": ["mean", "std"],
    })
    comp.to_csv(f"{output_dir}/table_segmentation_performance.csv")

    if "corrosion_scale" in df.columns:
        scale_tbl = df.groupby(["dataset", "corrosion_scale", "model"]).agg({
            "iou": ["mean", "std"],
            "fnr": ["mean", "std"],
            "recall": ["mean", "std"],
        })
        scale_tbl.to_csv(f"{output_dir}/table_corrosion_scale_risk.csv")

    if Path(summary_csv).exists():
        sdf = pd.read_csv(summary_csv)
        sdf.to_csv(f"{output_dir}/table_efficiency_carbon.csv", index=False)
