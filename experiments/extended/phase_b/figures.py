"""Plot multiclass Phase B validation results at measured physical budgets."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

DATASETS = {"optdigits": "UCI Optical Digits", "letter": "UCI Letter Recognition"}
STYLES = {
    "apoz": ("APoZ", "#496F9E", "o"),
    "contribution": ("Contribution-aware", "#A44016", "D"),
    "random": ("Random, mean of 5 draws", "#787878", "x"),
    "incoming_l2": ("Incoming neuron L2", "#6A4291", "s"),
    "taylor": ("First-order Taylor", "#08775F", "^"),
}


def _plot(ax, rows, dataset, stage, errors=False):
    panel = [r for r in rows if r["dataset"] == dataset and r["stage"] == stage]
    for method, (label, color, marker) in STYLES.items():
        group = [r for r in panel if r["method"] == method]
        x = [r["actual_parameter_reduction"] for r in group]
        y = [r["validation_accuracy_mean"] for r in group]
        ax.errorbar(x, y, yerr=[r["validation_accuracy_seed_sd"] for r in group] if errors else None,
                    label=label, color=color, marker=marker, markersize=5, linewidth=1.5,
                    capsize=3, linestyle="--" if method == "random" else "-")
    ax.set(xticks=x, title=DATASETS[dataset])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def write_figures(out, summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    for ax, name in zip(axes, DATASETS, strict=True):
        _plot(ax, summary, name, "after", errors=True)
    axes[0].set_ylabel("Validation accuracy")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.supxlabel("Actual parameter reduction")
    fig.suptitle("Structured pruning after fine-tuning · mean ± sample SD across 3 seeds",
                 fontweight="bold")
    fig.savefig(out / "method_accuracy_vs_compression.png", dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharey="row", layout="constrained")
    for row, stage in enumerate(("before", "after")):
        for col, name in enumerate(DATASETS):
            _plot(axes[row, col], summary, name, stage)
        axes[row, 0].set_ylabel("Immediate validation accuracy" if stage == "before"
                               else "Fine-tuned validation accuracy")
    axes[0, 1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.supxlabel("Actual parameter reduction")
    fig.suptitle("Immediate pruning impact and recovery · means across 3 seeds", fontweight="bold")
    fig.savefig(out / "immediate_vs_finetuned_accuracy.png", dpi=190)
    plt.close(fig)
