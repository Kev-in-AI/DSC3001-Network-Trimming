"""Run the Phase A multiclass capacity and matched-pruning validation pilots."""

import argparse
import csv
import hashlib
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from src.data import PROJECT_ROOT
from src.extended.data import DATA_DIR, SOURCES, load_development
from src.extended.model import Schedule, evaluate_splits, initialize, train
from src.extended.pruning import check_compaction, prune, score_layers
from src.model import parameter_metrics
from src.pruning import proportional_plans

OUTPUT_DIR = PROJECT_ROOT / "results" / "extended"
SEEDS = (2, 7, 11)
CAPACITIES = {"small": (32, 16), "medium": (64, 32), "large": (128, 64, 32)}
TARGETS = (0.2, 0.4, 0.6)
SCHEDULES = {
    "optdigits": (Schedule(45, 0.003), Schedule(15, 0.001)),
    "letter": (Schedule(75, 0.003), Schedule(20, 0.001)),
}
METHODS = ("apoz", "contribution")
MARGIN_PP = 0.5


def _json(path, value):
    draft = path.with_suffix(path.suffix + ".tmp")
    draft.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draft.replace(path)


def _freeze(path, value):
    normalized = json.loads(json.dumps(value, allow_nan=False))
    if path.exists():
        if json.loads(path.read_text()) != normalized:
            raise ValueError(f"Existing protocol differs: {path}. Use a separate output directory.")
    else:
        _json(path, normalized)


def _csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value) if isinstance(value, (tuple, list)) else value
                for key, value in row.items()
            })


def _complexity(params):
    metrics = parameter_metrics(params)
    return {
        "parameters": metrics["total_parameters"],
        "weights": metrics["weights"],
        "biases": metrics["biases"],
        "dense_macs_per_sample": metrics["dense_multiply_adds_per_example"],
    }


def _timed_train(data, checkpoint, schedule, batch_seed):
    start = perf_counter()
    params, history = train(data.fit, data.validation, checkpoint, schedule, batch_seed=batch_seed)
    return params, history, perf_counter() - start


def _curves(curves, dataset, capacity, seed, stage, method, target, history):
    curves.extend(
        {"dataset": dataset, "capacity": capacity, "seed": seed, "stage": stage,
         "method": method, "target_parameter_reduction": target, **point}
        for point in history
    )


def run_capacity(dataset, data):
    rows, curves, checkpoints = [], [], {}
    source = SOURCES[dataset]
    for capacity, hidden in CAPACITIES.items():
        widths = (source.features, *hidden, len(source.classes))
        for seed in SEEDS:
            checkpoint = initialize(widths, seed)
            params, history, seconds = _timed_train(data, checkpoint, SCHEDULES[dataset][0], 1000 + seed)
            checkpoints[capacity, seed] = params
            _curves(curves, dataset, capacity, seed, "capacity", "unpruned", 0, history)
            rows.append({
                "dataset": dataset, "capacity": capacity, "seed": seed, "widths": widths,
                **_complexity(params), "training_seconds": seconds, **history[-1],
            })
            print(f"{dataset} {capacity} seed={seed} val={history[-1]['validation_accuracy']:.2%} "
                  f"({seconds:.1f}s)", flush=True)
    return rows, curves, checkpoints


def select_capacity(rows):
    """Favor the smallest model close to the best mean final validation accuracy."""
    grouped = {name: [r for r in rows if r["capacity"] == name] for name in CAPACITIES}
    means = {
        name: mean(r["validation_accuracy"] for r in group) for name, group in grouped.items()
    }
    best = max(means.values())

    def choose(tolerance_pp):
        eligible = [name for name, value in means.items() if 100 * (best - value) <= tolerance_pp + 1e-12]
        return min(eligible, key=lambda name: grouped[name][0]["parameters"])

    return {
        "selected_capacity": choose(MARGIN_PP),
        "capacity_mean_validation_accuracy": means,
        "sensitivity_selected_capacity_at_tolerance_pp": {
            str(pp): choose(pp) for pp in (0.0, 0.5, 1.0)
        },
        "per_seed_highest_validation_accuracy_capacity": {
            str(seed): max((r for r in rows if r["seed"] == seed),
                           key=lambda r: (r["validation_accuracy"], -r["parameters"]))["capacity"]
            for seed in SEEDS
        },
    }


def run_pruning(dataset, data, selection, checkpoints, curves):
    rows = []
    capacity = selection["selected_capacity"]
    for seed in SEEDS:
        baseline = checkpoints[capacity, seed]
        scores = score_layers(data.fit[0], baseline)
        baseline_metrics = evaluate_splits(data.fit, data.validation, baseline)
        for plan in proportional_plans(selection["widths"], TARGETS):
            for method in METHODS:
                compact, retained = prune(baseline, scores[method], plan, method=method)
                error = check_compaction(data.fit[0], baseline, compact, retained)
                compact_counts = _complexity(compact)
                assert compact_counts["parameters"] == plan.total_parameters
                assert compact_counts["dense_macs_per_sample"] == plan.dense_multiply_adds_per_example
                before = evaluate_splits(data.fit, data.validation, compact)
                tuned, history, seconds = _timed_train(data, compact, SCHEDULES[dataset][1], 2000 + seed)
                _curves(curves, dataset, capacity, seed, "fine_tune", method, plan.target_reduction, history)
                after = {key: value for key, value in history[-1].items() if key != "epoch"}
                full_macs = _complexity(baseline)["dense_macs_per_sample"]
                rows.append({
                    "dataset": dataset, "capacity": capacity, "seed": seed, "method": method,
                    "target_parameter_reduction": plan.target_reduction,
                    "actual_parameter_reduction": plan.actual_reduction,
                    "actual_dense_mac_reduction": (full_macs - compact_counts["dense_macs_per_sample"]) / full_macs,
                    "full_widths": selection["widths"], "compact_widths": plan.widths,
                    "hidden_neurons_removed_per_layer": plan.neurons_removed,
                    "baseline_parameters": plan.baseline_parameters, "baseline_macs": full_macs,
                    **compact_counts,
                    "retained_original_neuron_ids": [indices.tolist() for indices in retained],
                    "masked_vs_compact_fit_max_logit_error": error, "fine_tune_seconds": seconds,
                    **{f"unpruned_{key}": value for key, value in baseline_metrics.items()},
                    **{f"before_{key}": value for key, value in before.items()},
                    **{f"after_{key}": value for key, value in after.items()},
                })
            print(f"{dataset} seed={seed} target={plan.target_reduction:.0%} both methods complete", flush=True)
    return rows


def summarize_capacity(rows):
    summary = []
    for dataset in SOURCES:
        for capacity in CAPACITIES:
            group = [r for r in rows if r["dataset"] == dataset and r["capacity"] == capacity]
            summary.append({
                "dataset": dataset, "capacity": capacity, "widths": group[0]["widths"],
                "parameters": group[0]["parameters"], "dense_macs_per_sample": group[0]["dense_macs_per_sample"],
                **{
                    f"mean_{key}": mean(r[key] for r in group)
                    for key in ("train_accuracy", "validation_accuracy", "train_cross_entropy",
                                "validation_cross_entropy", "training_seconds")
                },
                "validation_accuracy_sample_sd": stdev(r["validation_accuracy"] for r in group),
            })
    return summary


def summarize_pruning(rows):
    summary = []
    for dataset in SOURCES:
        for target in TARGETS:
            group = [r for r in rows if r["dataset"] == dataset and r["target_parameter_reduction"] == target]
            paired = {(r["method"], r["seed"]): r for r in group}
            for stage in ("before", "after"):
                accuracy = f"{stage}_validation_accuracy"
                delta = [100 * (paired["contribution", seed][accuracy] - paired["apoz", seed][accuracy])
                         for seed in SEEDS]
                summary.append({
                    "dataset": dataset, "stage": stage, "target_parameter_reduction": target,
                    "actual_parameter_reduction": group[0]["actual_parameter_reduction"],
                    "actual_dense_mac_reduction": group[0]["actual_dense_mac_reduction"],
                    "compact_widths": group[0]["compact_widths"],
                    "parameters": group[0]["parameters"],
                    "dense_macs_per_sample": group[0]["dense_macs_per_sample"],
                    **{
                        f"mean_{method}_validation_{metric}": mean(
                            paired[method, seed][f"{stage}_validation_{metric}"] for seed in SEEDS
                        )
                        for method in METHODS for metric in ("accuracy", "cross_entropy")
                    },
                    "contribution_minus_apoz_accuracy_pp": mean(delta),
                    "paired_sample_sd_pp": stdev(delta),
                    "paired_deltas_by_seed_pp": delta,
                })
    return summary


def _protocol():
    return {
        "scope": "Phase A capacity and pruning pilots; fit and validation only",
        "test_evaluated": False,
        "initialization_seeds": SEEDS,
        "capacity_candidates_hidden_widths": CAPACITIES,
        "schedules": {
            name: {"capacity": asdict(schedules[0]), "fine_tune": asdict(schedules[1])}
            for name, schedules in SCHEDULES.items()
        },
        "optimizer": "Adam, bias-corrected, no weight decay, no early stopping, reset moments for fine-tuning",
        "initialization": "NumPy PCG64; normal He for ReLU, inverse fan-in variance for logits, zero biases",
        "batch_order": "NumPy PCG64 permutation every epoch; capacity seed 1000+seed, fine-tune 2000+seed; keep last batch",
        "checkpoint_selection": f"Use final epoch. Choose smallest by parameters within {MARGIN_PP} pp of best mean validation accuracy.",
        "metrics": "Top-1 argmax accuracy and mean natural-log softmax cross-entropy.",
        "calibration": "Fit only, same selected unpruned checkpoint for both methods within each seed.",
        "scores": {
            "apoz": "Mean exact zeros in post-ReLU activations; higher removed first.",
            "contribution": "Mean absolute post-ReLU activations times L2 norm of outgoing weight column; lower removed first.",
        },
        "ties": "Smaller original hidden neuron ID removed first.",
        "target_parameter_reductions": TARGETS,
        "parameter_count": "All physically stored weights + biases.",
        "mac_count": "One dense multiply-accumulate per stored weight per example.",
        "plan": "Rice proportional allocation code, nearest feasible parameter reduction, shared physical widths.",
        "float_dtype": "float64",
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(), "blas": [
                {k: v for k, v in library.items() if k != "filepath"}
                for library in threadpool_info() if library["user_api"] == "blas"
            ],
            **{name: version(name) for name in ("numpy", "scikit-learn", "matplotlib", "threadpoolctl")},
        },
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__).resolve(), *(PROJECT_ROOT / "src" / "extended").glob("*.py"),
                PROJECT_ROOT / "src" / "pruning.py",
            )
        },
        "datasets": {name: {"uci_id": source.uci_id, "archive_sha256": source.sha256}
                     for name, source in SOURCES.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    datasets = {name: load_development(name, args.data_dir) for name in SOURCES}
    _freeze(out / "dataset_manifest.json", {name: data.manifest for name, data in datasets.items()})
    capacity_rows, curves, checkpoints, selections = [], [], {}, {}
    with threadpool_limits(limits=1, user_api="blas"):
        _freeze(out / "pilot_protocol.json", _protocol())
        for name, data in datasets.items():
            rows, history, checkpoints[name] = run_capacity(name, data)
            capacity_rows.extend(rows)
            curves.extend(history)
            selection = select_capacity(rows)
            winner = next(row for row in rows if row["capacity"] == selection["selected_capacity"])
            selections[name] = {**selection, "widths": winner["widths"]}
        _csv(out / "capacity_pilot.csv", capacity_rows)
        capacity_summary = summarize_capacity(capacity_rows)
        _csv(out / "capacity_summary.csv", capacity_summary)
        _freeze(out / "selected_architectures.json", {
            "test_evaluated": False, "selection_margin_pp": MARGIN_PP, "datasets": selections,
        })
        pruning_rows = []
        for name, data in datasets.items():
            pruning_rows.extend(run_pruning(name, data, selections[name], checkpoints[name], curves))
    _csv(out / "initial_pruning_validation.csv", pruning_rows)
    _csv(out / "initial_pruning_summary.csv", summarize_pruning(pruning_rows))
    _csv(out / "training_curves.csv", curves)
    from .figures import write_figures
    write_figures(out, capacity_summary, curves, selections)


if __name__ == "__main__":
    main()
