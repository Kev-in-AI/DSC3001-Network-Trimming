"""Summaries keep random draws nested within each trained initialization."""

from collections import defaultdict
from itertools import combinations, product
from statistics import mean, stdev

from .scoring import METHODS

METRICS = ("before_validation_accuracy", "after_validation_accuracy",
           "before_validation_cross_entropy", "after_validation_cross_entropy")


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"], row["target_parameter_reduction"], row["seed"], row["method"]].append(row)

    random, condition = [], {}
    for (dataset, target, seed, method), group in grouped.items():
        values = {metric: mean(row[metric] for row in group) for metric in METRICS}
        condition[dataset, target, seed, method] = values
        if method == "random":
            stats = {
                f"{metric}_{stat}": fn(row[metric] for row in group)
                for metric in METRICS for stat, fn in (("mean", mean), ("sd", stdev), ("min", min), ("max", max))
            }
            random.append({
                "dataset": dataset, "target_parameter_reduction": target, "seed": seed,
                "draw_count": len(group), **stats,
            })

    summary = []
    for dataset, target in sorted({key[:2] for key in grouped}):
        seeds = sorted({key[2] for key in grouped if key[:2] == (dataset, target)})
        exemplar = grouped[dataset, target, seeds[0], "apoz"][0]
        for stage in ("before", "after"):
            acc = f"{stage}_validation_accuracy"
            ce = f"{stage}_validation_cross_entropy"
            stage_rows = []
            for method in METHODS:
                paired = [condition[dataset, target, seed, method] for seed in seeds]
                ref = [condition[dataset, target, seed, "apoz"] for seed in seeds]
                diffs = [100 * (a[acc] - b[acc]) for a, b in zip(paired, ref, strict=True)]
                stage_rows.append({
                    "dataset": dataset, "target_parameter_reduction": target,
                    **{k: exemplar[k] for k in ("actual_parameter_reduction", "actual_dense_mac_reduction",
                                               "compact_widths", "parameters", "dense_macs_per_sample")},
                    "stage": stage, "method": method, "seed_count": len(seeds),
                    "validation_accuracy_mean": mean(v[acc] for v in paired),
                    "validation_accuracy_seed_sd": stdev(v[acc] for v in paired),
                    "validation_cross_entropy_mean": mean(v[ce] for v in paired),
                    "paired_accuracy_vs_apoz_pp_mean": mean(diffs),
                    "paired_accuracy_vs_apoz_pp_seed_sd": stdev(diffs),
                    "paired_accuracy_vs_apoz_pp_by_seed": diffs,
                })
            for rank, row in enumerate(
                sorted(stage_rows, key=lambda r: (-r["validation_accuracy_mean"], r["method"])), start=1
            ):
                row["rank_by_mean_accuracy"] = rank
            summary.extend(stage_rows)
    return summary, random


def selection_overlap(rows):
    """Use Jaccard on removed IDs, for all distinct method pairs at each checkpoint."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["dataset"], row["seed"], row["target_parameter_reduction"]][row["method"]].append(row)
    output = []
    for (dataset, seed, target), methods in groups.items():
        for lhs, rhs in combinations(METHODS, 2):
            for a, b in product(methods[lhs], methods[rhs]):
                for layer, (width, a_kept, b_kept) in enumerate(
                    zip(a["full_widths"][1:-1], a["retained_original_neuron_ids"],
                        b["retained_original_neuron_ids"], strict=True), start=1
                ):
                    left, right = set(range(width)) - set(a_kept), set(range(width)) - set(b_kept)
                    union = left | right
                    output.append({
                        "dataset": dataset, "seed": seed, "target_parameter_reduction": target,
                        "hidden_layer": layer, "left_method": lhs, "right_method": rhs,
                        "left_draw": a["draw"], "right_draw": b["draw"],
                        "intersection": len(left & right), "union": len(union),
                        "jaccard_removed": len(left & right) / len(union) if union else 1.0,
                        "replaced_removed_ids": len(left - right),
                    })
    return output
