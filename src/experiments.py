"""Run the fixed Step 3 Rice validation study with python -m src.experiments."""

import csv
import json
import platform
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from statistics import mean, stdev

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

from .data import (
    PROJECT_ROOT,
    TEST_FRACTION,
    TEST_SEED,
    VALIDATION_FRACTION,
    VALIDATION_SEED,
    development_split,
    load_rice,
    neural_inputs,
    teaching_split,
)
from .model import (
    EPOCHS,
    LEARNING_RATE,
    WIDTHS,
    binary_metrics,
    fine_tune,
    forward,
    hidden_activations,
    parameter_metrics,
    train,
)
from .pruning import (
    apoz_scores,
    compact_network,
    contribution_scores,
    proportional_plans,
    select_retained,
)

SEEDS = (2, 7, 11)
TARGETS = (0.2, 0.4, 0.6)
FINE_TUNE_EPOCHS = 200
PRIMARY = ("apoz", "contribution")
ABLATIONS = ("activation_only", "outgoing_norm_only")
STAGES = ("before_fine_tune", "after_fine_tune")


@dataclass
class ExperimentResults:
    rows: list = field(default_factory=list)
    overlap: list = field(default_factory=list)
    curves: list = field(default_factory=list)


def tie_details(scores, removed, *, prune_high):
    """Summarize exact ties and the cutoff group split by original ID."""
    _, counts = np.unique(scores, return_counts=True)
    cutoff = (min if prune_high else max)(scores[list(removed)])
    at_cutoff = set(np.flatnonzero(scores == cutoff).tolist())
    strict = set(np.flatnonzero(scores > cutoff if prune_high else scores < cutoff).tolist())
    return {
        "tied_groups": int(np.count_nonzero(counts > 1)),
        "neurons_in_ties": int(counts[counts > 1].sum()),
        "tied_neuron_fraction": float(counts[counts > 1].sum() / scores.size),
        "cutoff": float(cutoff),
        "cutoff_removed_ids": sorted(at_cutoff & removed),
        "cutoff_retained_ids": sorted(at_cutoff - removed),
        "cutoff_splits_tie": bool(at_cutoff & removed and at_cutoff - removed),
    }, strict, at_cutoff


def selection_overlap(apoz, contribution, score_vectors):
    """Compare same-size removed sets and separate APoZ tie-resolvable swaps."""
    apoz_ties, mandatory, boundary = tie_details(score_vectors["apoz"], apoz, prune_high=True)
    contribution_ties, _, _ = tie_details(
        score_vectors["contribution"], contribution, prune_high=False
    )
    replacements = len(apoz - contribution)
    unavoidable = max(len(mandatory - contribution), len(contribution - (mandatory | boundary)))
    return {
        "removed_per_method": len(apoz),
        "intersection_count": len(apoz & contribution),
        "union_count": len(apoz | contribution),
        "jaccard": len(apoz & contribution) / len(apoz | contribution),
        "replacements_per_method": replacements,
        "symmetric_difference": 2 * replacements,
        "apoz_tie_resolvable_replacements": replacements - unavoidable,
        "beyond_apoz_tie_replacements": unavoidable,
        **{f"apoz_{key}": value for key, value in apoz_ties.items()},
        **{f"contribution_{key}": value for key, value in contribution_ties.items()},
    }


def _row(seed, method, plan, params, stage, metrics, baseline_correct, removed, ties):
    complexity = parameter_metrics(params)
    widths = [params[f"W{layer}"].shape[0] for layer in range(1, len(params) // 2)]
    return {
        "seed": seed,
        "study": "ablation" if method in ABLATIONS else "primary",
        "method": method,
        "stage": stage,
        "target_reduction": plan.target_reduction if plan else 0.0,
        "actual_reduction": plan.actual_reduction if plan else 0.0,
        "hidden_widths": widths,
        **complexity,
        "removed_neuron_ids_by_layer": removed,
        "score_ties_by_layer": ties,
        "validation_correct": metrics["correct_predictions"],
        "validation_samples": metrics["samples"],
        "validation_accuracy": metrics["accuracy"],
        "validation_binary_cross_entropy": metrics["binary_cross_entropy"],
        "validation_change_vs_baseline_pp": (
            100 * (metrics["correct_predictions"] - baseline_correct) / metrics["samples"]
        ),
    }


def _record_curve(results, seed, method, target, history):
    if not np.isfinite(history).all():
        raise FloatingPointError("Training loss contains a non-finite value.")
    results.curves.extend(
        {
            "seed": seed,
            "method": method,
            "target_reduction": target,
            "epoch": epoch,
            "fit_pre_update_bce": loss,
        }
        for epoch, loss in enumerate(history, start=1)
    )


def _evaluate(features, labels, params):
    probabilities, _ = forward(features, params)
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("Validation probabilities contain a non-finite value.")
    return probabilities, binary_metrics(probabilities, labels)


def _compact_run(results, seed, method, plan, params, vectors, fit, validation, baseline_correct,
                 fine_tune_epochs, capture_checkpoint):
    prune_high = method == "apoz"
    retained = select_retained(vectors, plan.neurons_removed, prune_high=prune_high)
    removed = [set(range(vector.size)) - set(ids.tolist()) for vector, ids in zip(vectors, retained)]
    ties = [
        tie_details(vector, ids, prune_high=prune_high)[0] for vector, ids in zip(vectors, removed)
    ]
    original_ids = [sorted(ids) for ids in removed]
    compact = compact_network(params, retained)
    before, metrics = _evaluate(*validation, compact)
    row = _row(seed, method, plan, compact, STAGES[0], metrics, baseline_correct, original_ids, ties)
    if (
        tuple(row["hidden_widths"]) != plan.widths[1:-1]
        or row["total_parameters"] != plan.total_parameters
        or row["dense_multiply_adds_per_example"] != plan.dense_multiply_adds_per_example
    ):
        raise AssertionError("Physical compact model differs from the shared pruning plan.")
    results.rows.append(row)
    if capture_checkpoint is not None:
        capture_checkpoint(row, compact)

    tuned, history = fine_tune(*fit, compact, epochs=fine_tune_epochs, learning_rate=LEARNING_RATE)
    _record_curve(results, seed, method, plan.target_reduction, history)
    after, metrics = _evaluate(*validation, tuned)
    row = _row(seed, method, plan, tuned, STAGES[1], metrics, baseline_correct, original_ids, ties)
    results.rows.append(row)
    if capture_checkpoint is not None:
        capture_checkpoint(row, tuned)
    return removed, before, after


def run_experiment(fit, validation, *, seeds=SEEDS, baseline_epochs=EPOCHS,
                   fine_tune_epochs=FINE_TUNE_EPOCHS, include_ablations=True,
                   capture_checkpoint=None):
    """Run the analysis with no access to the held-out test partition.

    An optional collector receives each metric row and its read-only checkpoint.
    """
    results = ExperimentResults()
    plans = proportional_plans(WIDTHS, TARGETS)
    checkpoints = []
    with threadpool_limits(limits=1, user_api="blas"), np.errstate(
        over="raise", invalid="raise", divide="raise"
    ):
        for seed in seeds:
            try:
                params, history = train(*fit, seed=seed, epochs=baseline_epochs)
                _record_curve(results, seed, "unpruned", 0.0, history)
                _, baseline_metrics = _evaluate(*validation, params)
                baseline_correct = baseline_metrics["correct_predictions"]
                row = _row(seed, "unpruned", None, params, "unpruned", baseline_metrics,
                           baseline_correct, [], [])
                results.rows.append(row)
                if capture_checkpoint is not None:
                    capture_checkpoint(row, params)
            except FloatingPointError as error:
                raise RuntimeError(f"Unstable unpruned training for seed {seed}: {error}") from error
            activations = hidden_activations(fit[0], params)
            outgoing = tuple(params[f"W{layer + 1}"] for layer in range(1, len(activations) + 1))
            scores = {
                "apoz": tuple(apoz_scores(a) for a in activations),
                "contribution": tuple(contribution_scores(a, w) for a, w in zip(activations, outgoing)),
            }
            if include_ablations:
                scores.update(
                    activation_only=tuple(np.mean(np.abs(a), axis=1) for a in activations),
                    outgoing_norm_only=tuple(np.linalg.norm(w, axis=0) for w in outgoing),
                )
            checkpoints.append((seed, params, baseline_correct, scores))

        # Complete the paired comparison before running optional ablations.
        groups = (PRIMARY, ABLATIONS) if include_ablations else (PRIMARY,)
        for methods in groups:
            for seed, params, baseline_correct, scores in checkpoints:
                for plan in plans:
                    runs = {}
                    for method in methods:
                        try:
                            runs[method] = _compact_run(
                                results, seed, method, plan, params, scores[method],
                                fit, validation, baseline_correct, fine_tune_epochs, capture_checkpoint,
                            )
                        except FloatingPointError as error:
                            raise RuntimeError(
                                f"Unstable {method} run for seed {seed}, "
                                f"{plan.target_reduction:.0%} target: {error}"
                            ) from error
                    if methods == PRIMARY:
                        _record_overlap(results, seed, plan, runs, scores)
    return results


def _record_overlap(results, seed, plan, runs, scores):
    apoz, apoz_before, apoz_after = runs["apoz"]
    contribution, contribution_before, contribution_after = runs["contribution"]
    identical = apoz == contribution
    if identical:
        np.testing.assert_array_equal(apoz_before, contribution_before)
        np.testing.assert_array_equal(apoz_after, contribution_after)
    for layer, (a, c) in enumerate(zip(apoz, contribution), start=1):
        details = selection_overlap(a, c, {method: scores[method][layer - 1] for method in PRIMARY})
        results.overlap.append({
            "seed": seed,
            "target_reduction": plan.target_reduction,
            "actual_reduction": plan.actual_reduction,
            "hidden_layer": layer,
            "original_width": WIDTHS[layer],
            "apoz_removed_ids": sorted(a),
            "contribution_removed_ids": sorted(c),
            "identical_across_all_layers": identical,
            **details,
        })


def summarize(rows, overlap, *, partition="validation"):
    """Return per-seed paired differences and per-budget means and sample SDs."""
    samples = f"{partition}_samples"
    accuracy = f"{partition}_accuracy"
    correct = f"{partition}_correct"
    primary = {
        (row["target_reduction"], row["stage"], row["seed"], row["method"]): row
        for row in rows if row["study"] == "primary" and row["stage"] in STAGES
    }
    similarities = {
        (row["target_reduction"], row["seed"]): row["identical_across_all_layers"]
        for row in overlap
    }
    summary = []
    for target in sorted({key[0] for key in primary}):
        seeds = sorted({key[2] for key in primary if key[0] == target})
        for stage in STAGES:
            pairs = []
            for seed in seeds:
                apoz = primary[target, stage, seed, "apoz"]
                contribution = primary[target, stage, seed, "contribution"]
                n = apoz[samples]
                if n != contribution[samples]:
                    raise ValueError("Paired models must use the same evaluation sample count.")
                pair = {
                    "target_reduction": target,
                    "actual_reduction": apoz["actual_reduction"],
                    "stage": stage,
                    "row_type": "seed",
                    "seed": seed,
                    "seed_count": 1,
                    "identical_selection": similarities[target, seed],
                    f"apoz_{accuracy}": apoz[accuracy],
                    f"contribution_{accuracy}": contribution[accuracy],
                    "paired_correct_difference": (
                        contribution[correct] - apoz[correct]
                    ),
                    samples: n,
                    "paired_difference_pp": (
                        100 * (contribution[correct] - apoz[correct]) / n
                    ),
                    "paired_sample_sd_pp": None,
                }
                pairs.append(pair)
            if len({row[samples] for row in pairs}) != 1:
                raise ValueError("All seeds must use the same evaluation sample count.")
            differences = [row["paired_correct_difference"] for row in pairs]
            scale = 100 / pairs[0][samples]
            summary.extend(pairs)
            summary.append({
                **pairs[0],
                "row_type": "aggregate",
                "seed": None,
                "seed_count": len(pairs),
                "identical_selection": None,
                f"apoz_{accuracy}": mean(row[f"apoz_{accuracy}"] for row in pairs),
                f"contribution_{accuracy}": mean(
                    row[f"contribution_{accuracy}"] for row in pairs
                ),
                "paired_correct_difference": mean(differences),
                "paired_difference_pp": scale * mean(differences),
                "paired_sample_sd_pp": scale * stdev(differences) if len(differences) > 1 else None,
            })
    return summary


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(csv_values(row))


def csv_values(row):
    return {
        key: json.dumps(value, allow_nan=False) if isinstance(value, (list, dict)) else
        "" if value is None else str(value)
        for key, value in row.items()
    }


def write_tables(directory, results, summary, protocol):
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("experiment_results.csv", results.rows),
        ("experiment_summary.csv", summary),
        ("selection_overlap.csv", results.overlap),
        ("training_curves.csv", results.curves),
    ):
        _write_csv(directory / name, rows)
    (directory / "experimental_protocol.json").write_text(
        json.dumps(protocol, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _protocol(dataset, fit, validation, held_out_samples):
    with threadpool_limits(limits=1, user_api="blas"):
        blas = [
            {key: library.get(key) for key in (
                "internal_api", "version", "num_threads", "threading_layer", "architecture"
            )}
            for library in threadpool_info() if library["user_api"] == "blas"
        ]
    return {
        "study": "Controlled one-shot APoZ-based comparison on validation",
        "training_seeds": SEEDS,
        "architecture": WIDTHS,
        "baseline_epochs": EPOCHS,
        "fine_tune_epochs": FINE_TUNE_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "training": "One seeded baseline per seed. Full-batch gradient descent on fit from the "
        "corresponding initialization or compact checkpoint. Use the final update for each stage.",
        "loss": "Mean binary cross-entropy with natural logarithms, as in the teaching baseline.",
        "metric": "Fraction correct using probability > 0.5 for class 1.",
        "dataset": {
            "name": "UCI Rice (Cammeo and Osmancik)",
            "arff_sha256": dataset.arff_sha256,
            "original_notebook_sha256": dataset.notebook_sha256,
            "fit_samples": fit[1].size,
            "calibration_samples": fit[1].size,
            "validation_samples": validation[1].size,
            "held_out_samples": held_out_samples,
            "held_out_evaluated": False,
            "original_heldout_fraction": TEST_FRACTION,
            "validation_fraction_of_original_training": VALIDATION_FRACTION,
            "original_split_seed": TEST_SEED,
            "validation_split_seed": VALIDATION_SEED,
            "scaling": "StandardScaler fitted on fit only.",
        },
        "scores": {
            "apoz": "Mean of exact post-ReLU zeros by neuron, descending removal priority.",
            "contribution": "Mean absolute post-ReLU activation times L2 norm of the outgoing "
            "weight column, ascending removal priority.",
            "activation_only": "Mean absolute post-ReLU activation, ascending removal priority.",
            "outgoing_norm_only": "L2 norm of the outgoing weight column, ascending removal priority.",
        },
        "ties": "Exact score ties prune smaller zero-based original neuron IDs first within layer.",
        "overlap": "Jaccard is shared removed IDs divided by union. Replacements are half the "
        "symmetric difference. APoZ tie-resolvable replacements are observed replacements minus "
        "the minimum over all valid APoZ cutoff tie breaks with contribution IDs fixed.",
        "plans": [
            {**asdict(plan), "actual_reduction": plan.actual_reduction}
            for plan in proportional_plans(WIDTHS, TARGETS)
        ],
        "allocation": "Step 2 proportional quotas by original hidden widths. Select the nearest "
        "whole-model parameter budget and keep it shared across methods and seeds.",
        "counting": {
            "parameters": "All physically stored weights and biases, including the output bias.",
            "achieved_reduction": "(5351 - compact parameter count) / 5351.",
            "macs": "One dense multiply-accumulate per weight per example. Excludes bias additions, "
            "nonlinearities, and preprocessing.",
            "memory": "NumPy weight and bias array payloads in bytes, float64.",
        },
        "aggregation": "Contribution minus APoZ in percentage points within each seed and budget. "
        "Unweighted seed mean and sample standard deviation (ddof=1).",
        "ablations_completed": list(ABLATIONS),
        "latency_measured": False,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "blas": blas,
            **{
                package: version(package)
                for package in ("numpy", "scipy", "scikit-learn", "matplotlib", "threadpoolctl")
            },
        },
    }


def prepare_partitions(dataset):
    """Return fit and validation arrays plus the untouched holdout indices."""
    training, held_out = teaching_split(dataset.labels)
    fit_indices, validation_indices = development_split(dataset.labels, training)
    scaler = StandardScaler().fit(dataset.features[fit_indices])
    fit = neural_inputs(dataset, fit_indices, scaler)
    validation = neural_inputs(dataset, validation_indices, scaler)
    return fit, validation, held_out, scaler


def main():
    from .experiment_figures import write_figures

    dataset = load_rice()
    fit, validation, held_out, _ = prepare_partitions(dataset)
    results = run_experiment(fit, validation)
    summary = summarize(results.rows, results.overlap)
    protocol = _protocol(dataset, fit, validation, held_out.size)
    write_tables(PROJECT_ROOT / "results" / "tables", results, summary, protocol)
    write_figures(PROJECT_ROOT / "results" / "figures", results, summary)
    print(f"Wrote {len(results.rows)} validation rows and {len(results.curves)} fit-loss samples.")


if __name__ == "__main__":
    main()
