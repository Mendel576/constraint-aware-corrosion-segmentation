import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def setup_figures(output_dir="outputs/figures"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return output_dir


def plot_model_comparison(df, metric="iou", output_dir="outputs/figures"):
    setup_figures(output_dir)
    summary = df.groupby("model")[metric].agg(["mean", "std"]).dropna()
    if len(summary) == 0:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf"]
    ax.bar(
        summary.index,
        summary["mean"],
        yerr=summary["std"].fillna(0),
        capsize=5,
        color=colors[: len(summary)],
        edgecolor="black",
        linewidth=0.7,
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(metric.upper(), fontsize=11)
    ax.set_xlabel("Architecture", fontsize=11)
    ax.set_title(f"Segmentation {metric.upper()} Comparison (Mean +/- SD)", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/fig_comparison_{metric}.pdf", dpi=300)
    plt.close(fig)


def plot_multi_metric_bars(df, output_dir="outputs/figures"):
    setup_figures(output_dir)
    metrics = [m for m in ["iou", "precision", "recall", "f1", "accuracy"] if m in df.columns]
    if not metrics:
        return
    means = df.groupby("model")[metrics].mean()
    stds = df.groupby("model")[metrics].std().fillna(0)
    models = list(means.index)
    x = np.arange(len(models))
    width = 0.8 / len(metrics)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, m in enumerate(metrics):
        ax.bar(
            x + (i - len(metrics) / 2 + 0.5) * width,
            means[m].values,
            width=width,
            yerr=stds[m].values,
            capsize=3,
            label=m.upper(),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Multi-Metric Segmentation Performance Across Architectures", fontsize=12)
    ax.legend(ncol=len(metrics), loc="upper right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/fig_multi_metric_comparison.pdf", dpi=300)
    plt.close(fig)


def plot_training_curves(history_df, output_dir="outputs/figures"):
    setup_figures(output_dir)
    if history_df is None or len(history_df) == 0:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for model, grp in history_df.groupby("model"):
        agg = grp.groupby("epoch")[["train_loss", "val_loss"]].mean().reset_index()
        line, = ax.plot(agg["epoch"], agg["train_loss"], linewidth=2, label=f"{model} (Train)")
        ax.plot(agg["epoch"], agg["val_loss"], linestyle="--", color=line.get_color(), label=f"{model} (Val)")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_title("Training and Validation Convergence", fontsize=12)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/fig_training_convergence.pdf", dpi=300)
    plt.close(fig)


def plot_latency_vs_training(summary_df, output_dir="outputs/figures"):
    setup_figures(output_dir)
    if summary_df is None or len(summary_df) == 0:
        return
    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    models = summary_df["model"].tolist()
    x = np.arange(len(models))
    w = 0.35

    ax1.bar(x - w / 2, summary_df["train_minutes"], width=w, color="#1f77b4", label="Training Time (min)")
    ax1.set_ylabel("Training Time (min)", color="#1f77b4", fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=10)

    ax2 = ax1.twinx()
    ax2.bar(x + w / 2, summary_df["latency_p50_ms"], width=w, color="#ff7f0e", alpha=0.85, label="Inference Latency p50 (ms)")
    ax2.axhline(15.0, color="red", linestyle="--", linewidth=1, label="UAV RT Limit (15 ms)")
    ax2.axhline(33.0, color="darkred", linestyle=":", linewidth=1, label="Shore RT Limit (33 ms)")
    ax2.set_ylabel("Inference Latency (ms/img)", color="#ff7f0e", fontsize=11)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    ax1.set_title("Training Time vs. Real-Time Inference Latency", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/fig_training_vs_latency.pdf", dpi=300)
    plt.close(fig)


def plot_pareto(summary_df, output_dir="outputs/figures"):
    setup_figures(output_dir)
    if summary_df is None or len(summary_df) == 0:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    sizes = np.clip(summary_df["train_co2_g"].fillna(50).values * 4.0, 80, 900)
    for idx, row in summary_df.iterrows():
        ax.scatter(
            row["latency_p50_ms"],
            row["iou"],
            s=sizes[list(summary_df.index).index(idx)],
            alpha=0.75,
            edgecolors="black",
            label=f"{row['model']} ({row['train_co2_g']:.1f} g CO2)",
        )
        ax.annotate(row["model"], (row["latency_p50_ms"], row["iou"]), xytext=(6, 4), textcoords="offset points", fontsize=9)
    ax.axvline(15.0, color="red", linestyle="--", linewidth=1, label="15 ms UAV Limit")
    ax.axvline(33.0, color="gray", linestyle=":", linewidth=1, label="33 ms Shore Limit")
    ax.set_xlabel("Inference Latency p50 (ms)", fontsize=11)
    ax.set_ylabel("Mean IoU", fontsize=11)
    ax.set_title("Pareto Trade-off: Segmentation IoU vs. Latency & CO2 Footprint", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/fig_pareto_iou_latency.pdf", dpi=300)
    plt.close(fig)


def plot_error_distribution(df, output_dir="outputs/figures"):
    setup_figures(output_dir)
    models = list(df["model"].unique())
    if not models:
        return
    data = [df[df["model"] == m]["fnr"].dropna().values for m in models]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot(data)
    ax.set_xticklabels(models)
    ax.set_ylabel("False Negative Rate (FNR)", fontsize=11)
    ax.set_title("Industrial Risk: False Negative Rate Distribution", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/fig_fnr_distribution.pdf", dpi=300)
    plt.close(fig)


def plot_robustness(df, output_dir="outputs/figures"):
    setup_figures(output_dir)
    if df is None or len(df) == 0:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for model, subset in df.groupby("model"):
        summary = subset.groupby("severity")["iou"].mean()
        ax.plot(summary.index, summary.values, marker="o", linewidth=2, label=model)
    ax.set_xlabel("Visual Degradation Severity", fontsize=11)
    ax.set_ylabel("Mean IoU", fontsize=11)
    ax.set_title("Robustness Under Visual Perturbations", fontsize=12)
    ax.legend()
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/fig_robustness_iou.pdf", dpi=300)
    plt.close(fig)


def plot_cross_domain_heatmap(df, metric="iou", output_dir="outputs/figures"):
    setup_figures(output_dir)
    if df is None or len(df) == 0:
        return
    matrix = df.pivot_table(index="source_dataset", columns="target_dataset", values=metric, aggfunc="mean")
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix.values, cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_xticklabels(matrix.columns)
    ax.set_yticklabels(matrix.index)
    ax.set_xlabel("Target Domain")
    ax.set_ylabel("Source Domain")
    ax.set_title(f"Cross-Domain Generalization ({metric.upper()})")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", color="black", fontweight="bold")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/fig_cross_domain_{metric}.pdf", dpi=300)
    plt.close(fig)


def plot_qualitative_panel(samples, output_path):
    if not samples:
        return
    n_rows = len(samples)
    has_cam = any(s.get("cam") is not None for s in samples)
    n_cols = 5 if has_cam else 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.0 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    headers = ["Original", "Ground Truth", "Prediction", "Error Map (TP/FP/FN)"]
    if has_cam:
        headers.append("Grad-CAM")

    for r, s in enumerate(samples):
        axes[r, 0].imshow(s["image"])
        axes[r, 0].set_ylabel(s.get("title", f"Sample {r+1}"), fontsize=9)
        axes[r, 1].imshow(s["gt"], cmap="gray")
        axes[r, 2].imshow(s["pred"], cmap="gray")
        axes[r, 3].imshow(s["err"])
        if has_cam:
            axes[r, 4].imshow(s["image"])
            if s.get("cam") is not None:
                axes[r, 4].imshow(s["cam"], cmap="jet", alpha=0.45)
        for c in range(n_cols):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(headers[c], fontsize=10, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
