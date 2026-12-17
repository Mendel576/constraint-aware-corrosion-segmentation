"""Statistical analysis of the per-image metrics.

- Run-level (pooled / micro) metrics per (dataset, model, replicate), summarised as
  mean +/- SD across replicates; corrosion-free images do not distort them.
- Image-level tests use only images that contain corrosion (`gt_empty` False);
  corrosion-free images are summarised by the false-alarm rate.
- Friedman test and pairwise Wilcoxon signed-rank tests with Holm correction and
  matched-pairs rank-biserial effect sizes.
"""
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from metrics import pooled_metrics

METRICS = ["iou", "f1", "precision", "recall", "fnr", "fpr", "area_ratio_error"]
REPLICATE_COL = "seed"  # for k-fold datasets this column holds the fold id


def ensure_metric_columns(df):
    """Add gt_empty / false_alarm columns and agreement-based IoU on empty ground truth."""
    if "gt_empty" not in df.columns:
        df["gt_empty"] = (df["tp"] + df["fn"]) == 0
    if "false_alarm" not in df.columns:
        df["false_alarm"] = df["gt_empty"] & ((df["tp"] + df["fp"]) > 0)
    e = df["gt_empty"].astype(bool)
    pred_empty = (df["tp"] + df["fp"]) == 0
    df.loc[e, "iou"] = np.where(pred_empty[e], 1.0, 0.0)
    df.loc[e, "f1"] = df.loc[e, "iou"]
    df.loc[e, ["recall", "fnr"]] = np.nan
    return df


def bootstrap_ci(values, n_bootstrap=2000, seed=42):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return {"mean": np.nan, "lower_95": np.nan, "upper_95": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_bootstrap, len(values)))
    means = values[idx].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "lower_95": float(np.percentile(means, 2.5)),
        "upper_95": float(np.percentile(means, 97.5)),
        "n": int(len(values)),
    }


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def rank_biserial(a, b):
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = pd.Series(np.abs(d)).rank().values
    r_plus, r_minus = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((r_plus - r_minus) / (r_plus + r_minus))


def run_level_table(df):
    rows = []
    for (ds, model, rep), g in df.groupby(["dataset", "model", REPLICATE_COL]):
        rows.append({"dataset": ds, "model": model, REPLICATE_COL: rep, **pooled_metrics(g)})
    runs = pd.DataFrame(rows)
    num = [c for c in runs.columns if c not in ("dataset", "model", REPLICATE_COL)]
    summ = runs.groupby(["dataset", "model"])[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ["n_replicates"] = runs.groupby(["dataset", "model"]).size()
    return runs, summ.reset_index()


def run_statistical_analysis(metrics_csv, output_dir="outputs/analysis", metric="iou"):
    os.makedirs(output_dir, exist_ok=True)
    df = ensure_metric_columns(pd.read_csv(metrics_csv))
    avail = [m for m in METRICS if m in df.columns]

    runs, summ = run_level_table(df)
    runs.to_csv(os.path.join(output_dir, "run_level_metrics.csv"), index=False)
    summ.to_csv(os.path.join(output_dir, "run_level_summary.csv"), index=False)

    nonempty = df[~df["gt_empty"].astype(bool)]
    desc = nonempty.groupby(["dataset", "model"])[avail].agg(["mean", "std", "median"])
    desc.to_csv(os.path.join(output_dir, "descriptive_statistics_nonempty.csv"))

    boot_rows = []
    for (dataset, model), group in nonempty.groupby(["dataset", "model"]):
        for m in avail:
            boot_rows.append({"dataset": dataset, "model": model, "metric": m, **bootstrap_ci(group[m].values)})
    pd.DataFrame(boot_rows).to_csv(os.path.join(output_dir, "bootstrap_ci_nonempty.csv"), index=False)

    wilc_rows, fried_rows = [], []
    for dataset, group in nonempty.groupby("dataset"):
        img = group.groupby(["path", "model"])[metric].mean().reset_index()
        wide = img.pivot(index="path", columns="model", values=metric).dropna()
        models = list(wide.columns)
        if len(models) >= 3 and len(wide) >= 3:
            try:
                stat, pval = friedmanchisquare(*[wide[m].values for m in models])
                fried_rows.append({"dataset": dataset, "metric": metric, "models": ",".join(models),
                                   "n_images": len(wide), "statistic": float(stat), "pvalue": float(pval)})
            except ValueError:
                pass
        rows = []
        for a, b in itertools.combinations(models, 2):
            try:
                stat, pval = wilcoxon(wide[a], wide[b])
            except ValueError:
                stat, pval = np.nan, 1.0
            rows.append({"dataset": dataset, "metric": metric, "model_a": a, "model_b": b,
                         "n_images": len(wide),
                         "median_a": float(wide[a].median()), "median_b": float(wide[b].median()),
                         "statistic": float(stat), "pvalue": float(pval),
                         "rank_biserial": rank_biserial(wide[a], wide[b])})
        if rows:
            adj = holm([r["pvalue"] for r in rows])
            for r, p in zip(rows, adj):
                r["pvalue_holm"] = float(p)
                r["significant_0.05"] = bool(p < 0.05)
            wilc_rows.extend(rows)

    pd.DataFrame(wilc_rows).to_csv(os.path.join(output_dir, "wilcoxon_holm.csv"), index=False)
    pd.DataFrame(fried_rows).to_csv(os.path.join(output_dir, "friedman.csv"), index=False)
    return runs, summ
