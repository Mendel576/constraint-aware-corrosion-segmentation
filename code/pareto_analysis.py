import numpy as np
import pandas as pd

# Pareto front on pooled IoU, end-to-end p95 latency and training CO2
DEFAULT_MAXIMIZE = ["micro_iou"]
DEFAULT_MINIMIZE = ["e2e_p95_ms", "train_co2_g"]


def pareto_frontier(df, maximize=None, minimize=None):
    maximize = maximize or []
    minimize = minimize or []
    df = df.copy()
    # use only criteria that were actually measured (e.g. energy is NaN without NVML)
    metrics = [m for m in (maximize + minimize) if m in df.columns and df[m].notna().any()]
    df = df.dropna(subset=metrics)
    if len(df) == 0:
        return df
    scores = df[metrics].values.copy().astype(float)
    for i, metric in enumerate(metrics):
        if metric in minimize:
            scores[:, i] = -scores[:, i]
    n = len(scores)
    is_pareto = np.ones(n, dtype=bool)
    dominated_by = [""] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if np.all(scores[j] >= scores[i]) and np.any(scores[j] > scores[i]):
                is_pareto[i] = False
                dominated_by[i] = str(df.iloc[j]["model"])
                break
    df["pareto_efficient"] = is_pareto
    df["dominated_by"] = dominated_by
    return df


def analyze_pareto(summary_df_or_csv, output_path, maximize=None, minimize=None):
    df = pd.read_csv(summary_df_or_csv) if isinstance(summary_df_or_csv, str) else summary_df_or_csv
    out = pareto_frontier(df, maximize or DEFAULT_MAXIMIZE, minimize or DEFAULT_MINIMIZE)
    out.to_csv(output_path, index=False)
    return out
