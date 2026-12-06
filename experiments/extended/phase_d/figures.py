"""Figures from both stages of the frozen held-out evaluation."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiments.extended.phase_b.figures import DATASETS, STYLES
from .checkpoints import PRIMARY_POLICY, SECONDARY_POLICY


def _axes(rows, title, *, y="Top-1 test accuracy", accuracy=True):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    for ax, dataset in zip(axes, DATASETS, strict=True):
        ticks = sorted({r["actual_parameter_reduction"] for r in rows if r["dataset"] == dataset})
        ax.set(xticks=ticks, xlabel="Actual parameter reduction", title=DATASETS[dataset])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        if accuracy:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.grid(axis="y", alpha=.22)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel(y)
    fig.suptitle(title, fontweight="bold")
    return fig, axes


def _save(fig, out, name):
    fig.savefig(out / name, dpi=180)
    plt.close(fig)


def accuracy_figures(out, summaries):
    rows = [r for r in summaries if r["stage"] == "after"]
    fig, axes = _axes(rows, "Locked held-out test · archived fine-tuning endpoint")
    for ax, dataset in zip(axes, DATASETS, strict=True):
        for method, (label, color, marker) in STYLES.items():
            group = sorted((r for r in rows if (r["dataset"], r["method"]) == (dataset, method)),
                           key=lambda r: r["actual_parameter_reduction"])
            ax.errorbar([r["actual_parameter_reduction"] for r in group],
                        [r["test_accuracy"] for r in group],
                        yerr=[r["test_accuracy_seed_sd"] for r in group],
                        color=color, marker=marker, label=label, capsize=3, linewidth=1.5)
    axes[1].legend(frameon=False, fontsize=8)
    _save(fig, out, "method_test_accuracy_vs_compression.png")

    fig, axes = _axes(rows, "Direct compact training versus pruning · locked held-out test")
    for ax, dataset in zip(axes, DATASETS, strict=True):
        for method, (label, color, _) in STYLES.items():
            group = sorted((r for r in rows if (r["dataset"], r["method"]) == (dataset, method)),
                           key=lambda r: r["actual_parameter_reduction"])
            ax.plot([r["actual_parameter_reduction"] for r in group], [r["test_accuracy"] for r in group],
                    "--", color=color, label=label, alpha=.7)
        for policy, label, color, marker in (
            (PRIMARY_POLICY, "Scratch · baseline epochs", "#14283A", "s"),
            (SECONDARY_POLICY, "Scratch · matched training MACs", "#9C517D", "^"),
        ):
            group = sorted((r for r in summaries if r["dataset"] == dataset and r["policy"] == policy),
                           key=lambda r: r["actual_parameter_reduction"])
            ax.plot([r["actual_parameter_reduction"] for r in group], [r["test_accuracy"] for r in group],
                    marker=marker, color=color, linewidth=2, label=label)
    axes[1].legend(frameon=False, fontsize=7)
    _save(fig, out, "scratch_vs_pruning_test.png")


def difference_figures(out, paired):
    rows = [r for r in paired if r["scope"] == "seed_mean"]
    fig, axes = _axes(rows, "Paired held-out test differences · contribution minus APoZ",
                      y="Accuracy difference (percentage points)", accuracy=False)
    for ax, dataset in zip(axes, DATASETS, strict=True):
        ax.axhline(0, color="#182d3d", linewidth=.9)
        for stage, label, color, shift, marker in (
            ("before", "Immediately pruned", "#916323", -.01, "o"),
            ("after", "After archived fine-tuning", "#155878", .01, "s"),
        ):
            panel = [r for r in rows if (r["dataset"], r["stage"]) == (dataset, stage)]
            points = [r for r in paired if (r["scope"], r["dataset"], r["stage"]) == ("seed", dataset, stage)]
            ax.scatter([r["actual_parameter_reduction"] + shift for r in points],
                       [r["test_contribution_minus_apoz_pp"] for r in points], color=color, alpha=.32)
            ax.errorbar([r["actual_parameter_reduction"] + shift for r in panel],
                        [r["test_contribution_minus_apoz_pp"] for r in panel],
                        yerr=[r["test_seed_sd_pp"] for r in panel],
                        fmt=marker, color=color, capsize=4, label=label)
    axes[1].legend(frameon=False, fontsize=8, title="Mean ± sample SD", title_fontsize=8)
    _save(fig, out, "contribution_vs_apoz_paired_test.png")

    final = [r for r in rows if r["stage"] == "after"]
    fig, axes = _axes(final, "Validation vs held-out test · paired contribution gains after fine-tuning",
                      y="Contribution − APoZ (percentage points)", accuracy=False)
    for ax, dataset in zip(axes, DATASETS, strict=True):
        panel = [r for r in final if r["dataset"] == dataset]
        ax.axhline(0, color="#182d3d", linewidth=.9)
        for partition, label, color, shift, marker in (
            ("validation", "Validation · 3 seeds", "#28588B", -.01, "o"),
            ("test", "Held-out test · 3 seeds", "#B7512B", .01, "s"),
        ):
            ax.errorbar([r["actual_parameter_reduction"] + shift for r in panel],
                        [r[f"{partition}_contribution_minus_apoz_pp"] for r in panel],
                        yerr=[r[f"{partition}_seed_sd_pp"] for r in panel],
                        fmt=marker, color=color, capsize=4, label=label)
    axes[1].legend(frameon=False, fontsize=8, title="Mean ± sample SD", title_fontsize=8)
    _save(fig, out, "validation_vs_test_comparison.png")


def write_figures(out, grouped, paired):
    accuracy_figures(out, [r for r in grouped if r["scope"] == "seed_mean"])
    difference_figures(out, paired)
