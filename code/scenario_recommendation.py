"""Constraint-aware architecture selection.

  1. hard constraints (feasibility filter) per requirement profile:
       L(m) <= L_max, Q(m) >= Q_min, R(m) >= R_min, C(m) <= C_max
  2. preference objectives among feasible candidates: weighted sum of
     min-max normalised criteria (normalised over the feasible set only).
  3. a sensitivity sweep over (L_max, Q_min) showing where the feasible set
     and the selected architecture change.

Thresholds and weights are read from config.yaml (`scenarios:`); DEFAULT_SCENARIOS
is used only when the configuration defines none.
"""
import numpy as np
import pandas as pd

HIGHER_IS_BETTER = {"micro_iou", "micro_f1", "micro_recall", "micro_precision", "iou", "recall",
                    "micro_iou_rel", "micro_recall_rel"}

DEFAULT_SCENARIOS = {
    "A_onboard_realtime": {
        "constraints": {"e2e_p95_ms": ("<=", 33.0), "micro_iou": (">=", 0.65)},
        "weights": {"micro_iou": 0.4, "e2e_p95_ms": 0.4, "train_co2_g": 0.2},
    },
    "B_high_quality_offline": {
        "constraints": {"micro_iou": (">=", 0.70), "micro_recall": (">=", 0.80)},
        "weights": {"micro_iou": 0.6, "micro_recall": 0.3, "train_co2_g": 0.1},
    },
    "C_sustainable_retraining": {
        "constraints": {"e2e_p95_ms": ("<=", 100.0), "micro_iou": (">=", 0.65)},
        "weights": {"train_co2_g": 0.6, "micro_iou": 0.4},
    },
}


def _ok(value, op, thr):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return value <= thr if op == "<=" else value >= thr


def _normalise(values, higher_is_better):
    v = np.asarray(values, dtype=float)
    lo, hi = np.nanmin(v), np.nanmax(v)
    if not np.isfinite(lo) or hi == lo:
        return np.ones_like(v)
    n = (v - lo) / (hi - lo)
    return n if higher_is_better else 1.0 - n


def feasibility_matrix(summary_df, scenarios):
    rows = []
    for name, sc in scenarios.items():
        for _, r in summary_df.iterrows():
            violated = [f"{c}{op}{thr}" for c, (op, thr) in sc["constraints"].items()
                        if not _ok(r.get(c, np.nan), op, thr)]
            rows.append({"scenario": name, "model": r["model"], "feasible": not violated,
                         "violated_constraints": ";".join(violated)})
    return pd.DataFrame(rows)


def select(summary_df, scenario):
    feas = summary_df[[all(_ok(r.get(c, np.nan), op, thr) for c, (op, thr) in scenario["constraints"].items())
                       for _, r in summary_df.iterrows()]].copy()
    if feas.empty:
        return feas, None
    score, wsum = np.zeros(len(feas)), 0.0
    for m, w in scenario["weights"].items():
        if m in feas.columns and not feas[m].isna().all():
            score += w * _normalise(feas[m].values, m in HIGHER_IS_BETTER)
            wsum += w
    feas["utility"] = score / max(wsum, 1e-9)
    feas = feas.sort_values("utility", ascending=False)
    return feas, feas.iloc[0]["model"]


def generate_scenario_recommendations(summary_df, output_csv, scenarios=None):
    scenarios = scenarios or DEFAULT_SCENARIOS
    rows = []
    for name, sc in scenarios.items():
        feas, best = select(summary_df, sc)
        rows.append({
            "scenario": name,
            "feasible_set": ",".join(feas["model"]) if len(feas) else "",
            "n_feasible": len(feas),
            "selected_model": best if best is not None else "NONE (no feasible architecture)",
            "utility": float(feas.iloc[0]["utility"]) if len(feas) else np.nan,
            "constraints": "; ".join(f"{c}{op}{t}" for c, (op, t) in sc["constraints"].items()),
        })
    out = pd.DataFrame(rows)
    out.to_csv(output_csv, index=False)
    feasibility_matrix(summary_df, scenarios).to_csv(output_csv.replace(".csv", "_feasibility.csv"), index=False)
    return out


def sensitivity_sweep(summary_df, output_csv, latency_col="e2e_p95_ms", quality_col="micro_iou",
                      latency_grid=None, quality_grid=None, weights=None):
    """Which architectures are feasible / selected as L_max and Q_min vary."""
    latency_grid = latency_grid or [5, 10, 15, 20, 25, 33, 50, 75, 100]
    quality_grid = quality_grid or [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    weights = weights or {quality_col: 0.5, latency_col: 0.3, "train_co2_g": 0.2}
    rows = []
    for L in latency_grid:
        for Q in quality_grid:
            sc = {"constraints": {latency_col: ("<=", L), quality_col: (">=", Q)}, "weights": weights}
            feas, best = select(summary_df, sc)
            rows.append({"L_max_ms": L, "Q_min": Q, "n_feasible": len(feas),
                         "feasible_set": ",".join(sorted(feas["model"])) if len(feas) else "",
                         "selected_model": best or "NONE"})
    out = pd.DataFrame(rows)
    out.to_csv(output_csv, index=False)
    return out


def scenarios_from_config(cfg):
    sc = cfg.get("scenarios")
    if not sc:
        return DEFAULT_SCENARIOS
    parsed = {}
    for name, s in sc.items():
        parsed[name] = {
            "constraints": {k: (v[0], float(v[1])) for k, v in s["constraints"].items()},
            "weights": {k: float(v) for k, v in s["weights"].items()},
            "apply_to": s.get("apply_to", "all"),
        }
    return parsed
