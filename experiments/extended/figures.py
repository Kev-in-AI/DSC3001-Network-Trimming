"""Static plots for the fit/validation capacity pilots."""

from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def write_figures(directory, capacity, curves, selections):
    datasets = (("optdigits", "UCI Optical Digits"), ("letter", "UCI Letter Recognition"))
    palette = {"small": "#285A93", "medium": "#137A65", "large": "#B55622"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, (dataset, title) in zip(axes, datasets):
        rows = [r for r in capacity if r["dataset"] == dataset]
        x = np.arange(len(rows))
        fit = [r["mean_train_accuracy"] for r in rows]
        validation = [r["mean_validation_accuracy"] for r in rows]
        ax.vlines(x, validation, fit, color="#b4c4d0", linewidth=1.6)
        ax.plot(x, fit, "o", color="#285A93", label="Fit mean")
        ax.errorbar(x, validation, yerr=[r["validation_accuracy_sample_sd"] for r in rows],
                    fmt="s", color="#14715f", capsize=3, label="Validation mean ± seed SD")
        ax.set(
            title=title, ylim=(0.87, 1.018), xlim=(-0.45, 2.45), xticks=x,
            xticklabels=[
                f'{r["capacity"].title()}\n{r["parameters"]:,} params' +
                ("\nSelected" if r["capacity"] == selections[dataset]["selected_capacity"] else "\n")
                for r in rows
            ],
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].legend(loc="lower left", frameon=False)
    fig.suptitle("Capacity pilot · final accuracy across three seeds", fontweight="bold")
    fig.savefig(directory / "capacity_comparison.png", dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, (dataset, title) in zip(axes, datasets):
        for name, color in palette.items():
            rows = [r for r in curves if r["dataset"] == dataset
                    and r["capacity"] == name and r["stage"] == "capacity"]
            epochs = sorted({r["epoch"] for r in rows})
            for partition, style in (("train", "--"), ("validation", "-")):
                y = [mean(r[f"{partition}_cross_entropy"] for r in rows if r["epoch"] == epoch)
                     for epoch in epochs]
                label = f"{name.title()} {'fit' if partition == 'train' else partition}"
                ax.plot(epochs, y, style, color=color, label=label)
        ax.set(title=title, xlabel="Epoch", ylabel="Mean cross-entropy")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Capacity pilot · fit and validation learning curves", fontweight="bold")
    fig.savefig(directory / "capacity_learning_curves.png", dpi=190)
    plt.close(fig)
