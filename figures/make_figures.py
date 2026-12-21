"""Regenerate the figures of the article from the stored results.

Usage:  python make_figures.py [path/to/results]
Default results folder: ../results next to this script's folder.
Figures are written next to this script (PNG, 400 dpi). CPU only, a few seconds.
"""
import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
R = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "legend.frameon": False, "axes.titlelocation": "left"})

ORDER = ["unet", "unet_r34", "deeplabv3", "fpn", "maskrcnn", "yolov8-seg"]
NAME = {"unet": "U-Net", "unet_r34": "U-Net-R34", "deeplabv3": "DeepLabV3", "fpn": "FPN",
        "maskrcnn": "Mask R-CNN", "yolov8-seg": "YOLOv8n-seg"}
COL = {"unet": "#E69F00", "unet_r34": "#56B4E9", "deeplabv3": "#009E73", "fpn": "#0072B2",
       "maskrcnn": "#CC79A7", "yolov8-seg": "#D55E00"}
MRK = {"unet": "o", "unet_r34": "s", "deeplabv3": "^", "fpn": "D", "maskrcnn": "v", "yolov8-seg": "P"}
DSN = {"instance_corrosion_v2": "Instance-Corrosion v2", "liaci": "LIACi", "mavecodd": "MaVeCoDD"}
DARK = ("fpn", "deeplabv3", "yolov8-seg")

M = pd.read_csv(R / "model_summary.csv")
RI = pd.read_csv(R / "reports/decision/run_indicators.csv")
PAR = {ds: set(pd.read_csv(R / f"reports/pareto_{ds}.csv").query("pareto_efficient")["model"])
       for ds in DSN}


def letter(ax, l, dx=-0.18):
    ax.text(dx, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


# ---- Fig. trade-off ------------------------------------------------------
def scatter_panel(ax, ds, xcol, xsd, xlab, thresholds=True):
    s = M[M.dataset == ds].set_index("model")
    ri = RI[RI.dataset == ds]
    for m in ORDER:
        g = ri[ri.model == m]
        ax.scatter(g[xcol], g["micro_iou"], s=10, color=COL[m], alpha=0.35, marker=MRK[m], linewidths=0)
        ef = m in PAR[ds]
        ax.errorbar(s.loc[m, xcol], s.loc[m, "micro_iou_mean"], xerr=s.loc[m, xsd], yerr=s.loc[m, "micro_iou_std"],
                    fmt=MRK[m], ms=6.5, color=COL[m], mfc=COL[m] if ef else "white", mec=COL[m], mew=1.3,
                    elinewidth=0.8, capsize=0, zorder=3)
    if thresholds:
        for L, t in [(16.7, "60 fps"), (33.3, "30 fps")]:
            ax.axvline(L, color="#6B6B6B", lw=0.8, ls="--", zorder=1)
            ax.text(L + 0.8, 0.98, t, transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=7, color="#6B6B6B")
    ax.set_xlabel(xlab)
    ax.set_ylabel("Pooled IoU")
    ax.margins(0.06)


fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
lat = "End-to-end p95 latency (ms)"
scatter_panel(axs[0, 0], "instance_corrosion_v2", "e2e_p95_ms", "e2e_p95_ms_sd", lat); axs[0, 0].set_title("Instance-Corrosion v2: quality against latency")
scatter_panel(axs[0, 1], "instance_corrosion_v2", "train_co2_g", "train_co2_g_sd", "Training emissions (g CO$_2$e)", False)
axs[0, 1].set_title("Instance-Corrosion v2: quality against training emissions")
scatter_panel(axs[1, 0], "liaci", "e2e_p95_ms", "e2e_p95_ms_sd", lat); axs[1, 0].set_title("LIACi (underwater video)")
scatter_panel(axs[1, 1], "mavecodd", "e2e_p95_ms", "e2e_p95_ms_sd", lat); axs[1, 1].set_title("MaVeCoDD (dry dock)")
for a, l in zip(axs.flat, "abcd"):
    letter(a, l)
h = [Line2D([], [], ls="", marker=MRK[m], color=COL[m], ms=6) for m in ORDER]
h += [Line2D([], [], ls="", marker="o", mfc="white", mec="#6B6B6B", ms=6)]
fig.legend(h, [NAME[m] for m in ORDER] + ["open = Pareto-dominated"], loc="lower center", ncol=7,
           bbox_to_anchor=(0.5, -0.01), handletextpad=0.2, columnspacing=0.8)
fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.4)
fig.savefig(HERE / "fig_tradeoff.png"); plt.close(fig)


# ---- Fig. threshold sensitivity -------------------------------------------
def sens_panel(ax, f, qlab):
    d = pd.read_csv(R / f)
    Ls, Qs = sorted(d.L_max_ms.unique()), sorted(d.Q_min.unique())
    for i, L in enumerate(Ls):
        for j, Q in enumerate(Qs):
            r = d[(d.L_max_ms == L) & (d.Q_min == Q)].iloc[0]
            m = r.selected_model
            if m == "NONE":
                ax.add_patch(Rectangle((i - .5, j - .5), 1, 1, facecolor="white", edgecolor="#BBBBBB", hatch="////", lw=.4))
                ax.text(i, j, "0", ha="center", va="center", fontsize=7, color="#6B6B6B")
            else:
                ax.add_patch(Rectangle((i - .5, j - .5), 1, 1, facecolor=COL[m], edgecolor="white", lw=.8))
                ax.text(i, j, str(int(r.n_feasible)), ha="center", va="center", fontsize=7,
                        color="white" if m in DARK else "black")
    ax.set_xlim(-.5, len(Ls) - .5); ax.set_ylim(-.5, len(Qs) - .5)
    ax.set_xticks(range(len(Ls))); ax.set_xticklabels([f"{L:g}" for L in Ls])
    ax.set_yticks(range(len(Qs))); ax.set_yticklabels([f"{q:.2f}" for q in Qs])
    ax.set_xlabel("Latency limit $L_{max}$ (ms, p95)"); ax.set_ylabel(qlab)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    return d


fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
d1 = sens_panel(axs[0], "reports/selection_sensitivity_rel_instance_corrosion_v2.csv", "Relative quality $q_{min}$ (IoU / best IoU)")
axs[0].set_title("Domain-relative quality requirement")
d2 = sens_panel(axs[1], "reports/selection_sensitivity_abs_instance_corrosion_v2.csv", "Absolute quality $Q_{min}$ (pooled IoU)")
axs[1].set_title("Absolute quality requirement")
for a, l in zip(axs, "ab"):
    letter(a, l, -0.2)
used = [m for m in ORDER if m in set(d1.selected_model) | set(d2.selected_model)]
h = [Rectangle((0, 0), 1, 1, facecolor=COL[m]) for m in used] + \
    [Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#BBBBBB", hatch="////")]
fig.legend(h, [NAME[m] + " selected" for m in used] + ["no feasible architecture"], loc="lower center",
           ncol=len(h), bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2.5)
fig.savefig(HERE / "fig_sensitivity.png"); plt.close(fig)

# ---- Fig. decision robustness ---------------------------------------------
SC = ["A1_onboard_60fps", "A2_onboard_30fps", "B_high_quality_offline", "C_sustainable_retraining",
      "A2abs_onboard_30fps_instance_corrosion_v2", "Babs_high_quality_instance_corrosion_v2"]
SCN = dict(zip(SC, ["A1", "A2", "B", "C", "A2-abs", "B-abs"]))
fp = pd.read_csv(R / "reports/decision/feasibility_probability.csv")
fo = fp[fp.dataset == "instance_corrosion_v2"].pivot(index="model", columns="scenario", values="p_feasible").loc[ORDER, SC]
ws = pd.read_csv(R / "reports/decision/weight_sensitivity.csv"); wo = ws[ws.dataset == "instance_corrosion_v2"]
ra = pd.read_csv(R / "reports/decision/rule_agreement.csv").set_index(["dataset", "scenario"])
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axs[0]
im = ax.imshow(fo.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(fo.shape[0]):
    for j in range(fo.shape[1]):
        v = fo.values[i, j]
        ax.text(j, i, f"{v:.2f}" if v not in (0, 1) else f"{v:.0f}", ha="center", va="center", fontsize=7,
                color="white" if v > 0.6 else "black")
ax.set_xticks(range(len(SC))); ax.set_xticklabels([SCN[s] for s in SC], rotation=45, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([NAME[m] for m in ORDER])
ax.set_xlabel("Requirement profile"); ax.set_title("Probability of feasibility over seeds")
for sp in ax.spines.values():
    sp.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[0, 0.5, 1]); cb.set_label("Share of seeds feasible"); cb.outline.set_visible(False)
ax = axs[1]
for k, s in enumerate(SC):
    left = 0
    g = wo[wo.scenario == s].set_index("selected_model")["frequency"]
    for m in ORDER:
        if m in g.index:
            ax.barh(k, g[m], left=left, color=COL[m], edgecolor="white", lw=0.6, height=0.7)
            if g[m] >= 0.12:
                ax.text(left + g[m] / 2, k, f"{g[m]:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if m in DARK else "black")
            left += g[m]
    r = ra.loc[("instance_corrosion_v2", s)]
    ax.text(1.03, k, " / ".join(NAME[r[x]].replace("YOLOv8n-seg", "YOLO") for x in ["weighted_sum", "lexicographic", "topsis"]),
            va="center", ha="left", fontsize=7)
ax.set_yticks(range(len(SC))); ax.set_yticklabels([SCN[s] for s in SC]); ax.set_ylim(5.5, -1.1)
ax.text(1.03, -0.75, "WS / LEX / TOPSIS", fontsize=7, ha="left", va="center", color="#6B6B6B")
ax.set_xlim(0, 1); ax.set_xticks([0, .5, 1]); ax.set_xticklabels(["0", "50%", "100%"])
ax.set_xlabel("Share of 2000 random weight vectors"); ax.set_title("Selection under random preference weights")
for a, l in zip(axs, "ab"):
    letter(a, l, -0.28)
used = [m for m in ORDER if m in set(wo.selected_model)]
axs[1].legend([Rectangle((0, 0), 1, 1, facecolor=COL[m]) for m in used], [NAME[m] for m in used],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=len(used))
fig.tight_layout(w_pad=1.0)
fig.savefig(HERE / "fig_robustness_decision.png"); plt.close(fig)

# ---- Fig. transfer -----------------------------------------------------------
cd = pd.read_csv(R / "cross_domain/cross_domain_runs.csv")
cm = cd.groupby(["source_dataset", "target_dataset", "model"])["micro_iou"].mean()
best = M.groupby("dataset")["micro_iou_mean"].max()
Mi = M.set_index(["dataset", "model"])["micro_iou_mean"]
cols = [("instance_corrosion_v2", "instance_corrosion_v2"), ("liaci", "liaci"), ("mavecodd", "mavecodd"), ("instance_corrosion_v2", "liaci"),
        ("instance_corrosion_v2", "mavecodd"), ("liaci", "instance_corrosion_v2"), ("liaci", "mavecodd"), ("mavecodd", "instance_corrosion_v2"), ("mavecodd", "liaci")]
A = np.array([[(Mi[(t, m)] if s == t else cm[(s, t, m)]) / best[t] for s, t in cols] for m in ORDER])
fig, ax = plt.subplots(figsize=(7.2, 2.9))
im = ax.imshow(A, cmap="viridis", vmin=0, vmax=1, aspect="auto")
for i in range(A.shape[0]):
    for j in range(A.shape[1]):
        ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=7, color="black" if A[i, j] > 0.55 else "white")
ax.axvline(2.5, color="white", lw=3)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels([DSN[t] if s == t else f"{DSN[s]}$\\rightarrow${DSN[t]}" for s, t in cols], rotation=30, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([NAME[m] for m in ORDER])
ax.text(1, -0.85, "Trained and tested in domain", ha="center", va="bottom", fontsize=8)
ax.text(5.5, -0.85, "Trained on source, tested on target (no retraining)", ha="center", va="bottom", fontsize=8)
ax.set_ylim(5.5, -1.2)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=[0, 0.5, 0.9, 1])
cb.set_label("IoU / best in-domain IoU\non target dataset"); cb.outline.set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "fig_transfer.png"); plt.close(fig)

# ---- Fig. latency distributions ---------------------------------------------
rows = []
for f in glob.glob(str(R / "runs/instance_corrosion_v2_*/latency_raw.csv")):
    name = Path(f).parent.name[len("instance_corrosion_v2_"):]
    d = pd.read_csv(f); d["model"] = name.rsplit("_", 1)[0]; rows.append(d)
LAT = pd.concat(rows)
fig, ax = plt.subplots(figsize=(3.5, 2.7))
data = [LAT[LAT.model == m]["e2e_ms"].values for m in ORDER]
bp = ax.boxplot(data, orientation="horizontal", whis=(5, 95), showfliers=False, widths=0.55, patch_artist=True,
                medianprops=dict(color="black", lw=1))
for p, m in zip(bp["boxes"], ORDER):
    p.set_facecolor(COL[m]); p.set_alpha(0.85); p.set_edgecolor(COL[m])
for i in range(len(ORDER)):
    ax.plot(np.percentile(data[i], 95), i + 1, "|", color="black", ms=9, mew=1.6)
for L, t in [(16.7, "60 fps"), (33.3, "30 fps")]:
    ax.axvline(L, color="#6B6B6B", lw=0.8, ls="--")
    ax.text(L + 0.8, 0.99, t, transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=7, color="#6B6B6B")
ax.set_yticks(range(1, 7)); ax.set_yticklabels([NAME[m] for m in ORDER]); ax.invert_yaxis()
ax.set_xscale("log"); ax.set_xticks([10, 20, 50]); ax.set_xticklabels(["10", "20", "50"]); ax.minorticks_off()
ax.set_xlim(8.5, 90)
ax.set_xlabel("End-to-end latency per frame (ms)"); ax.set_title("Latency distributions, Instance-Corrosion v2 test set")
fig.tight_layout()
fig.savefig(HERE / "fig_latency.png"); plt.close(fig)
print("figures written to", HERE)
