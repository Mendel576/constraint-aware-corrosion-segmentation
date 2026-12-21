"""Decision analysis - CPU only, runs on the saved results in seconds.

Turns the measured indicators into engineering decisions and tests how
robust those decisions are. Nothing here needs a GPU or re-training: if the
decision rules, thresholds or weights change, only this script is re-run.

Outputs (reports/decision/):
  run_indicators.csv            one row per (dataset, model, replicate)
  feasibility_probability.csv   P(model satisfies every hard constraint) over replicates,
                                with a 95% Wilson score interval
  rule_agreement.csv            selection by weighted sum / lexicographic / TOPSIS, and the
                                absolute fitness-for-use check of the selection
  weight_sensitivity.csv        selection frequency under random preference weights
  selection_stability.csv       selection frequency across replicates
  decision_transfer.csv         is the architecture chosen on dataset A still
                                feasible on dataset B (cross-domain quality)?
"""
from pathlib import Path

import numpy as np
import pandas as pd

from scenario_recommendation import HIGHER_IS_BETTER, _normalise, _ok

INDICATORS = ["micro_iou", "micro_f1", "micro_recall", "micro_precision", "false_alarm_rate",
              "e2e_p95_ms", "e2e_mean_ms", "model_p95_ms", "e2e_energy_per_frame_j",
              "train_energy_kwh", "train_co2_g", "train_minutes", "params"]


# ----------------------------------------------------------------------------
def build_run_indicators(out):
    out = Path(out)
    runs = pd.read_csv(out / "analysis" / "run_level_metrics.csv").rename(columns={"seed": "replicate"})
    eff = pd.read_csv(out / "efficiency.csv")
    runs["replicate"] = runs["replicate"].astype(str)
    eff["replicate"] = eff["replicate"].astype(str)
    cols = ["dataset", "model", "replicate"] + [c for c in INDICATORS if c in eff.columns and c not in runs.columns]
    df = runs.merge(eff[cols], on=["dataset", "model", "replicate"], how="left")
    # quality relative to the best architecture of the same domain (replicate means)
    for c in ["micro_iou", "micro_recall"]:
        if c in df.columns:
            best = df.groupby(["dataset", "model"])[c].mean().groupby("dataset").max()
            df[f"{c}_rel"] = df[c] / df["dataset"].map(best)
    # quality relative to the best architecture of the same domain (replicate means)
    for c in ["micro_iou", "micro_recall"]:
        if c in df.columns:
            best = df.groupby(["dataset", "model"])[c].mean().groupby("dataset").max()
            df[f"{c}_rel"] = df[c] / df["dataset"].map(best)
    rob = out / "robustness" / "robustness_runs.csv"
    if rob.exists():
        r = pd.read_csv(rob)
        r = r[r.corruption != "clean"].groupby(["model", "replicate"])["iou_drop_rel"].mean().reset_index()
        r["replicate"] = r["replicate"].astype(str)
        r = r.rename(columns={"iou_drop_rel": "robust_iou_drop"})
        df = df.merge(r, on=["model", "replicate"], how="left")
    return df


def feasible(row, constraints):
    return all(_ok(row.get(c, np.nan), op, thr) for c, (op, thr) in constraints.items())


# ----------------------------------------------------------------------------
# decision rules (all applied to the feasible set only)
def rule_weighted(df, weights):
    s, w = np.zeros(len(df)), 0.0
    for m, wt in weights.items():
        if m in df and df[m].notna().any():
            s += wt * _normalise(df[m].values, m in HIGHER_IS_BETTER)
            w += wt
    return df["model"].values[int(np.argmax(s / max(w, 1e-9)))]


def wilson_interval(k, n, z=1.959964):
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def rule_lexicographic(df, weights, tol=0.01, reverse_ties=False):
    """Most important criterion first; ties within `tol` (relative) go to the next.

    Criteria with equal weight are examined in the order in which the scenario
    declares them (or in the reverse order with `reverse_ties`).
    """
    cand = df.copy()
    items = list(weights.items())
    if reverse_ties:
        items = items[::-1]
    for m, _ in sorted(items, key=lambda kv: -kv[1]):
        if m not in cand or cand[m].isna().all():
            continue
        hib = m in HIGHER_IS_BETTER
        best = cand[m].max() if hib else cand[m].min()
        band = abs(best) * tol
        cand = cand[(cand[m] >= best - band) if hib else (cand[m] <= best + band)]
        if len(cand) == 1:
            break
    return cand["model"].values[0]


def rule_topsis(df, weights):
    crit = [m for m in weights if m in df and df[m].notna().any()]
    X = df[crit].values.astype(float)
    norm = X / (np.sqrt((X ** 2).sum(axis=0)) + 1e-12)
    w = np.array([weights[m] for m in crit], dtype=float)
    V = norm * (w / w.sum())
    hib = np.array([m in HIGHER_IS_BETTER for m in crit])
    ideal = np.where(hib, V.max(0), V.min(0))
    anti = np.where(hib, V.min(0), V.max(0))
    d_pos = np.sqrt(((V - ideal) ** 2).sum(1))
    d_neg = np.sqrt(((V - anti) ** 2).sum(1))
    return df["model"].values[int(np.argmax(d_neg / (d_pos + d_neg + 1e-12)))]


RULES = {"weighted_sum": rule_weighted, "lexicographic": rule_lexicographic, "topsis": rule_topsis}


def decide(df, scenario, rule="weighted_sum"):
    feas = df[[feasible(r, scenario["constraints"]) for _, r in df.iterrows()]]
    if feas.empty:
        return "NONE"
    if len(feas) == 1:
        return feas["model"].values[0]
    return RULES[rule](feas.reset_index(drop=True), scenario["weights"])


# ----------------------------------------------------------------------------
def run_decision_analysis(out, scenarios, n_weight_samples=2000, seed=42, fitness_min_iou=0.50,
                          dataset_order=None):
    out = Path(out)
    ddir = out / "reports" / "decision"
    ddir.mkdir(parents=True, exist_ok=True)
    runs = build_run_indicators(out)
    runs.to_csv(ddir / "run_indicators.csv", index=False)
    mean = runs.groupby(["dataset", "model"]).mean(numeric_only=True).reset_index()
    rng = np.random.default_rng(seed)

    feas_rows, rule_rows, wsens_rows, stab_rows = [], [], [], []
    order = dataset_order or sorted(runs["dataset"].unique())
    for ds in order:
        sub = runs[runs.dataset == ds]
        msub = mean[mean.dataset == ds].reset_index(drop=True)
        for sc_name, sc in scenarios.items():
            if sc.get("apply_to", "all") != "all" and ds not in sc["apply_to"]:
                continue
            # (1) probability of feasibility across replicates
            for m, g in sub.groupby("model"):
                ok = [feasible(r, sc["constraints"]) for _, r in g.iterrows()]
                lo, hi = wilson_interval(int(np.sum(ok)), len(ok))
                feas_rows.append({"dataset": ds, "scenario": sc_name, "model": m,
                                  "p_feasible": float(np.mean(ok)), "n_replicates": len(ok),
                                  "p_feasible_ci_low": lo, "p_feasible_ci_high": hi})
            # (2) agreement between decision rules (on replicate means)
            row = {"dataset": ds, "scenario": sc_name}
            for rn in RULES:
                row[rn] = decide(msub, sc, rn)
            row["all_rules_agree"] = len({row[r] for r in RULES}) == 1
            feas = msub[[feasible(r, sc["constraints"]) for _, r in msub.iterrows()]]
            row["lexicographic_reversed_ties"] = (
                rule_lexicographic(feas.reset_index(drop=True), sc["weights"], reverse_ties=True)
                if len(feas) > 1 else row["lexicographic"])
            sel = msub[msub.model == row["weighted_sum"]]
            row["selected_micro_iou"] = float(sel["micro_iou"].iloc[0]) if len(sel) else float("nan")
            row["fit_for_use"] = bool(len(sel)) and row["selected_micro_iou"] >= fitness_min_iou
            rule_rows.append(row)
            # (3) sensitivity to preference weights (Dirichlet sampling)
            keys = list(sc["weights"])
            picks = []
            for _ in range(n_weight_samples):
                w = rng.dirichlet(np.ones(len(keys)))
                picks.append(decide(msub, {"constraints": sc["constraints"],
                                           "weights": dict(zip(keys, w))}))
            for m, f in pd.Series(picks).value_counts(normalize=True).items():
                wsens_rows.append({"dataset": ds, "scenario": sc_name, "selected_model": m, "frequency": float(f)})
            # (4) stability across replicates (decision taken on each replicate)
            reps = sub["replicate"].unique()
            picks = [decide(sub[sub.replicate == r].reset_index(drop=True), sc) for r in reps]
            for m, f in pd.Series(picks).value_counts(normalize=True).items():
                stab_rows.append({"dataset": ds, "scenario": sc_name, "selected_model": m,
                                  "frequency": float(f), "n_replicates": len(reps)})

    pd.DataFrame(feas_rows).to_csv(ddir / "feasibility_probability.csv", index=False)
    pd.DataFrame(rule_rows).to_csv(ddir / "rule_agreement.csv", index=False)
    pd.DataFrame(wsens_rows).to_csv(ddir / "weight_sensitivity.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(ddir / "selection_stability.csv", index=False)

    # (5) decision transfer: choose on source dataset, check feasibility on target
    cd = out / "cross_domain" / "cross_domain_runs.csv"
    if cd.exists():
        cross = pd.read_csv(cd)
        cross_m = cross.groupby(["source_dataset", "target_dataset", "model"]).mean(numeric_only=True).reset_index()
        rows = []
        for src, msub in mean.groupby("dataset"):
            for sc_name, sc in scenarios.items():
                if sc.get("apply_to", "all") != "all":
                    continue   # absolute thresholds are domain-specific
                chosen = decide(msub.reset_index(drop=True), sc)
                if chosen == "NONE":
                    continue
                base = msub[msub.model == chosen].iloc[0].to_dict()
                for _, t in cross_m[(cross_m.source_dataset == src) & (cross_m.model == chosen)].iterrows():
                    tgt = t["target_dataset"]
                    tsub = mean[mean.dataset == tgt].reset_index(drop=True)
                    ind = dict(base)
                    for k in ("micro_iou", "micro_f1", "micro_recall", "micro_precision", "false_alarm_rate"):
                        if k in t:
                            ind[k] = t[k]
                    # relative quality on the TARGET domain: transferred model vs the best
                    # architecture trained in that domain
                    for k in ("micro_iou", "micro_recall"):
                        if k in t and k in tsub and tsub[k].max() > 0:
                            ind[f"{k}_rel"] = t[k] / tsub[k].max()
                    rows.append({"scenario": sc_name, "source_dataset": src, "target_dataset": tgt,
                                 "selected_on_source": chosen, "source_micro_iou": base.get("micro_iou"),
                                 "target_micro_iou": t.get("micro_iou"),
                                 "target_micro_iou_rel": ind.get("micro_iou_rel"),
                                 "still_feasible_on_target": feasible(ind, sc["constraints"]),
                                 "selected_if_trained_on_target": decide(tsub, sc) if len(tsub) else "NONE"})
        pd.DataFrame(rows).to_csv(ddir / "decision_transfer.csv", index=False)
    print(f"[decision] reports -> {ddir}")


if __name__ == "__main__":
    import argparse
    import yaml
    from scenario_recommendation import scenarios_from_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    run_decision_analysis(a.out or cfg.get("output_dir", "results"), scenarios_from_config(cfg))
