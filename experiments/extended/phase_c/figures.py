"""Visual summaries of the fit and validation diagnostics."""

from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from experiments.extended.phase_b.figures import DATASETS, STYLES

COLORS = ("#20588a", "#ad4a21", "#307663", "#6a4690")


def importance(out, rows):
    names = ("apoz_importance", "contribution", "incoming_l2", "taylor")
    labels = ("1 − APoZ", "Contribution", "Incoming L2", "Taylor")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, layout="constrained")
    for dataset, ax in zip(DATASETS, axes, strict=True):
        layers = sorted({r["layer"] for r in rows if r["dataset"] == dataset})
        for offset, name, label, color in zip((-.27, -.09, .09, .27), names, labels, COLORS):
            subset = [r for r in rows if r["dataset"] == dataset and r["method"] == name]
            for layer in layers:
                values = [r["spearman_rho"] for r in subset if r["layer"] == layer
                          and r["scope"] == "seed" and r["spearman_rho"] is not None]
                ax.scatter(np.full(len(values), layer + offset), values, s=19, color=color, alpha=.36)
            points = [r for r in subset if r["scope"] == "seed_mean" and r["spearman_rho"] is not None]
            ax.scatter([r["layer"] + offset for r in points], [r["spearman_rho"] for r in points],
                       marker="D", s=42, color=color, label=label)
        ax.axhline(0, color="#8995a0", lw=1)
        ax.set(title=DATASETS[dataset], xticks=layers, xlabel="Hidden layer", ylim=(-1.02, 1.02),
               xlim=(.55, max(layers) + .45))
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Spearman ρ with signed fit CE damage")
    axes[1].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Does predicted importance rank single-neuron damage?\nDots show seeds and diamonds show seed means",
                 fontweight="bold")
    fig.savefig(out / "importance_vs_damage.png", dpi=180)
    plt.close(fig)


def recovery(out, rows):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.3), layout="constrained", sharex=True)
    for col, dataset in enumerate(DATASETS):
        subset = [r for r in rows if r["dataset"] == dataset]
        epochs = sorted({r["epoch"] for r in subset})
        archived = subset[0]["archived_endpoint_epoch"]
        for row_no, metric in enumerate(("validation_accuracy", "validation_cross_entropy")):
            ax = axes[row_no, col]
            for method, (label, color, _) in STYLES.items():
                if method == "random":
                    label = "Random, fixed draw 0"
                points = [
                    mean(r[metric] for r in subset if r["method"] == method and r["epoch"] == epoch)
                    for epoch in epochs
                ]
                ax.plot(epochs, points, label=label, color=color, lw=1.7)
            ax.axvspan(archived, 200, color="#8396a7", alpha=.09)
            ax.axvline(archived, color="#5d6974", ls=":", lw=1.2)
            ax.grid(axis="y", alpha=.22)
            ax.set_xscale("symlog", linthresh=5)
            ax.set_xticks([0, 5, 20, 50, 100, 200], labels=[0, 5, 20, 50, 100, 200])
        axes[0, col].set_title(f"{DATASETS[dataset]} · archived epoch {archived}")
        axes[0, col].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1, col].set_xlabel("Fine-tuning epoch")
    axes[0, 0].set_ylabel("Validation accuracy")
    axes[1, 0].set_ylabel("Validation cross-entropy")
    axes[1, 1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Strongest matched budget · shaded region is the diagnostic continuation",
                 fontweight="bold")
    fig.savefig(out / "finetuning_recovery.png", dpi=180)
    plt.close(fig)


def scratch(out, rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", sharey=True)
    for dataset, ax in zip(DATASETS, axes, strict=True):
        subset = [r for r in rows if r["dataset"] == dataset]
        reductions = sorted({r["actual_parameter_reduction"] for r in subset})
        for policy, label, color in (
            ("same_baseline_epochs", "Scratch · same baseline epochs", COLORS[0]),
            ("matched_training_macs", "Scratch · matched training MACs", COLORS[3]),
        ):
            means = [mean(r["validation_accuracy"] for r in subset
                          if r["policy"] == policy and r["actual_parameter_reduction"] == x)
                     for x in reductions]
            ax.plot(reductions, means, "o-", color=color, label=label)
        for method in ("apoz", "contribution", "incoming_l2", "taylor", "random"):
            label, color, _ = STYLES[method]
            means = [mean(r[f"{method}_pruned_then_tuned_validation_accuracy"] for r in subset
                          if r["policy"] == "same_baseline_epochs" and r["actual_parameter_reduction"] == x)
                     for x in reductions]
            ax.plot(reductions, means, "--", color=color, alpha=.75, linewidth=1.25,
                    label=f"{label} · pruned")
        ax.set(xticks=reductions, xlabel="Actual parameter reduction", title=DATASETS[dataset])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Validation accuracy")
    axes[1].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Training directly versus pruning and fine-tuning · same final widths",
                 fontweight="bold")
    fig.savefig(out / "pruned_vs_scratch.png", dpi=180)
    plt.close(fig)


def cpu_latency(out, rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), layout="constrained", sharey=True)
    for dataset, ax in zip(DATASETS, axes, strict=True):
        subset = [r for r in rows if r["dataset"] == dataset]
        for batch, color in zip((1, 64, 256), COLORS, strict=False):
            group = [r for r in subset if r["batch_size"] == batch]
            y = np.array([r["median_us_per_batch"] for r in group])
            lo = np.array([r["p10_us_per_batch"] for r in group])
            hi = np.array([r["p90_us_per_batch"] for r in group])
            x = [r["actual_parameter_reduction"] for r in group]
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o-", color=color, capsize=4,
                        label=f"Batch {batch}")
        ax.set(title=DATASETS[dataset], xlabel="Actual parameter reduction", yscale="log")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Microseconds per batch · log scale")
    axes[1].legend(frameon=False)
    fig.suptitle("Measured CPU inference · median and 10th–90th percentiles", fontweight="bold")
    fig.savefig(out / "cpu_latency.png", dpi=180)
    plt.close(fig)


def write_figures(out, summary, curves, direct, inference):
    importance(out, summary)
    recovery(out, curves)
    scratch(out, direct)
    cpu_latency(out, inference)
