"""Presentation figures from the recorded Step 3 validation study."""

from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

BLUE = "#2463a4"
ORANGE = "#ba5325"
INK = "#1a2d3b"
METHODS = (("apoz", "APoZ", BLUE, "o"), ("contribution", "Contribution", ORANGE, "s"))
STAGE_LABELS = {
    "before_fine_tune": "Before fine-tuning",
    "after_fine_tune": "After fine-tuning",
}


def _save(fig, directory, name):
    fig.savefig(directory / name, dpi=200, facecolor="white")
    plt.close(fig)


def _accuracy(directory, rows, summary, stage, *, partition="validation"):
    accuracy = f"{partition}_accuracy"
    label_partition = "TEST" if partition == "test" else "Validation"
    aggregated = [row for row in summary if row["row_type"] == "aggregate" and row["stage"] == stage]
    baselines = [row[accuracy] for row in rows if row["method"] == "unpruned"]
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for key, label, color, marker in METHODS:
        for row in rows:
            if row["method"] == key and row["stage"] == stage:
                ax.scatter(row["actual_reduction"], row[accuracy], color=color,
                           alpha=0.23, marker=marker, s=36, zorder=2)
        ax.plot(
            [row["actual_reduction"] for row in aggregated],
            [row[f"{key}_{accuracy}"] for row in aggregated],
            label=f"{label} mean", color=color, marker=marker, linewidth=2.25,
            markerfacecolor="white", markeredgewidth=1.6, zorder=3,
        )
    ax.axhline(mean(baselines), linestyle="--", color=INK, linewidth=1.15, label="Unpruned mean")
    ax.set(
        title=f"{label_partition} accuracy · {STAGE_LABELS[stage]}",
        xlabel="Actual reduction in stored parameters",
        ylabel=f"{label_partition} accuracy",
        xticks=[row["actual_reduction"] for row in aggregated],
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.25)
    legend_title = "Faint markers show individual seeds"
    if partition == "test":
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17),
                  ncol=3, title=legend_title)
    else:
        ax.legend(frameon=False, fontsize=9, loc="best", title=legend_title)
    _save(fig, directory, f"{partition}_accuracy_{stage}.png")


def _paired(directory, summary, *, partition="validation"):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True, layout="constrained")
    seeds = sorted({row["seed"] for row in summary if row["row_type"] == "seed"})
    for ax, (stage, title) in zip(axes, STAGE_LABELS.items()):
        groups = [row for row in summary if row["row_type"] == "aggregate" and row["stage"] == stage]
        for offset, seed, color, marker in zip(
            (-0.20, -0.06, 0.08), seeds, (BLUE, ORANGE, "#32826c"), ("o", "s", "^")
        ):
            pairs = [row for row in summary if row["seed"] == seed and row["stage"] == stage]
            ax.scatter(
                np.arange(len(pairs)) + offset, [row["paired_difference_pp"] for row in pairs],
                color=color, marker=marker, s=44, label=f"Seed {seed}", zorder=3,
            )
        ax.errorbar(
            np.arange(len(groups)) + 0.23, [row["paired_difference_pp"] for row in groups],
            yerr=[row["paired_sample_sd_pp"] for row in groups], fmt="D", color=INK,
            capsize=4, markersize=4, linewidth=1.2, label="Mean ± sample SD", zorder=4,
        )
        ax.axhline(0, color=INK, linewidth=0.9, alpha=0.65)
        ax.set(
            title=title, xlabel="Actual parameter reduction",
            xticks=np.arange(len(groups)),
            xticklabels=[f'{row["actual_reduction"]:.2%}' for row in groups],
            xlim=(-0.45, len(groups) - 0.55),
        )
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Contribution − APoZ (percentage points)")
    axes[1].legend(frameon=False, fontsize=9, loc="best")
    label_partition = "TEST" if partition == "test" else "validation"
    fig.suptitle(f"Paired {label_partition} accuracy differences", fontsize=15, fontweight="bold")
    _save(fig, directory, f"{partition}_paired_differences.png")


def _overlap(directory, rows):
    keys = sorted({(row["seed"], row["target_reduction"]) for row in rows})
    values = {(row["seed"], row["target_reduction"], row["hidden_layer"]): row for row in rows}
    layers = sorted({row["hidden_layer"] for row in rows})
    similarity = np.array([[values[*key, layer]["jaccard"] for layer in layers] for key in keys])
    fig, ax = plt.subplots(figsize=(7.3, 6), layout="constrained")
    image = ax.imshow(similarity, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for i, j in np.ndindex(similarity.shape):
        value = similarity[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                color="white" if value > 0.65 else INK, fontsize=10)
    for i in range(1, len(keys)):
        if keys[i][0] != keys[i - 1][0]:
            ax.axhline(i - 0.5, color="white", linewidth=2.5)
    ax.set(
        title="Neuron-selection overlap · Fit calibration",
        xticks=range(len(layers)), xticklabels=[f"Layer {layer}" for layer in layers],
        yticks=range(len(keys)), yticklabels=[f"Seed {seed} · {target:.0%} target" for seed, target in keys],
    )
    fig.colorbar(image, ax=ax, label="Jaccard similarity of removed neuron IDs")
    _save(fig, directory, "selection_overlap.png")


def write_figures(directory, results, summary):
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        for stage in STAGE_LABELS:
            _accuracy(directory, results.rows, summary, stage)
        _paired(directory, summary)
        _overlap(directory, results.overlap)


def write_test_figures(directory, rows, summary, validation_summary):
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        _accuracy(directory, rows, summary, "after_fine_tune", partition="test")
        _paired(directory, summary, partition="test")
        _compare_splits(directory, validation_summary, summary)


def _compare_splits(directory, validation, test):
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    for table, name, color, marker, offset in (
        (validation, "VALIDATION · 610 examples", BLUE, "o", -0.10),
        (test, "TEST · 762 examples", ORANGE, "s", 0.10),
    ):
        means = [row for row in table if row["row_type"] == "aggregate"
                 and row["stage"] == "after_fine_tune"]
        ax.errorbar(
            np.arange(len(means)) + offset, [row["paired_difference_pp"] for row in means],
            yerr=[row["paired_sample_sd_pp"] for row in means],
            label=name, fmt=marker, color=color, capsize=5, linewidth=1.5,
        )
    ax.axhline(0, color=INK, linewidth=0.85)
    ax.set(
        title="VALIDATION and TEST · After fine-tuning",
        xlabel="Actual parameter reduction",
        ylabel="Contribution − APoZ (percentage points)",
        xticks=np.arange(len(means)),
        xticklabels=[f'{row["actual_reduction"]:.2%}' for row in means],
        xlim=(-0.4, len(means) - 0.6),
    )
    ax.legend(frameon=False, title="Seed mean ± sample SD")
    ax.grid(axis="y", alpha=0.22)
    _save(fig, directory, "validation_vs_test_paired_differences.png")
