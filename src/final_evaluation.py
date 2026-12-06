"""Freeze the Step 3 methodology and evaluate the locked held-out models."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .data import LABELS, PROJECT_ROOT, load_rice, neural_inputs
from .experiments import (
    PRIMARY,
    STAGES,
    _protocol,
    _write_csv,
    csv_values,
    prepare_partitions,
    run_experiment,
    summarize,
)
from .model import binary_metrics, forward

TABLES = PROJECT_ROOT / "results" / "tables"
LOCK_PATH = TABLES / "final_protocol.json"
ARCHIVE_FILES = (
    "experimental_protocol.json",
    "experiment_results.csv",
    "experiment_summary.csv",
    "selection_overlap.csv",
    "training_curves.csv",
)
MODEL_FILES = ("data.py", "model.py", "pruning.py", "experiments.py", "final_evaluation.py")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def build_lock(protocol):
    """Construct the protocol from the existing implementation and checked archives."""
    protocol = json.loads(json.dumps(protocol, allow_nan=False))
    archived = json.loads((TABLES / "experimental_protocol.json").read_text(encoding="utf-8"))
    if protocol != archived:
        raise RuntimeError("Step 3 protocol or environment differs from the archived record.")
    return {
        "study": "Locked final held-out test evaluation",
        "locked_step3_protocol": protocol,
        "archive_sha256": {name: _sha256(TABLES / name) for name in ARCHIVE_FILES},
        "model_source_sha256": {name: _sha256(PROJECT_ROOT / "src" / name) for name in MODEL_FILES},
        "test_evaluation": {
            "samples": protocol["dataset"]["held_out_samples"],
            "methods": ["unpruned", *PRIMARY],
            "compact_stages": list(STAGES),
            "ablation_scope": "Step 3 validation only",
            "split": "Original stratified held-out indices. Use the fit-only scaler.",
            "label_mapping": LABELS,
            "activations": "ReLU hidden layers and sigmoid binary output.",
            "initialization": "NumPy legacy RandomState per seed. Weights and biases are sampled "
            "from a standard normal and scaled by 0.1.",
            "calibration": "Use fit inputs only, once per seed on the shared unpruned checkpoint.",
            "fine_tuning": "Start from each physical compact checkpoint. Apply the shared fit-only "
            "training loop without early stopping or checkpoint selection.",
            "metrics": "Report correct count, accuracy fraction and percent, and mean natural-log "
            "binary cross-entropy. Class 1 iff probability > 0.5.",
            "baseline_delta": "Percentage-point change from the same-seed unpruned test model.",
            "paired_delta": "Contribution minus APoZ in percentage points. Use the mean and sample "
            "SD across the three seed-level paired differences at each budget and stage.",
            "pre_test_verification": "Recreate the three baselines and 18 compact experiments with "
            "the shared runner. Require exact agreement with archived primary validation metrics, "
            "selection IDs and ties, paired summaries, and all primary fit-loss samples before "
            "transforming or predicting any held-out features.",
            "optimization_after_test": False,
        },
        "reproduce": ["python -m src.final_evaluation --freeze",
                      "MPLBACKEND=Agg python -m src.final_evaluation", "python -m pytest -q"],
    }


def verify_lock(path, expected, *, freeze):
    if freeze and not path.exists():
        with path.open("x", encoding="utf-8") as file:
            json.dump(expected, file, indent=2, allow_nan=False)
            file.write("\n")
        return
    if not path.is_file():
        raise RuntimeError("Create final_protocol.json with --freeze before test evaluation.")
    if json.loads(path.read_text(encoding="utf-8")) != expected:
        raise RuntimeError("The existing final protocol differs from this environment, code, or archive.")


def verify_archives(results, directory=TABLES):
    """Require exact agreement with the complete primary validation archive."""
    for name, actual, keep in (
        ("experiment_results.csv", results.rows, lambda row: row["study"] == "primary"),
        ("selection_overlap.csv", results.overlap, lambda row: True),
        ("experiment_summary.csv", summarize(results.rows, results.overlap), lambda row: True),
        ("training_curves.csv", results.curves, lambda row: row["method"] in ("unpruned", *PRIMARY)),
    ):
        archived = [row for row in _read_csv(directory / name) if keep(row)]
        if [csv_values(row) for row in actual] != archived:
            raise RuntimeError(f"Step 3 reproduction differs from {name}. Test evaluation aborted.")


def checkpoint_key(row):
    return row["seed"], row["method"], row["stage"], row["target_reduction"]


def score_checkpoints(rows, checkpoints, test, held_out_indices):
    """Score frozen checkpoints and record per-row probabilities and metrics."""
    test_x, labels = test
    metrics, predictions = [], []
    baseline_correct = {}
    with threadpool_limits(limits=1, user_api="blas"), np.errstate(
        over="raise", invalid="raise", divide="raise"
    ):
        for row in rows:
            seed, method, stage, target = checkpoint_key(row)
            p, _ = forward(test_x, checkpoints[seed, method, stage, target])
            if not np.isfinite(p).all():
                raise FloatingPointError(f"Non-finite test predictions for {seed}, {method}, {stage}.")
            values = binary_metrics(p, labels)
            correct, samples = values["correct_predictions"], values["samples"]
            if method == "unpruned":
                baseline_correct[seed] = correct
            metrics.append({
                **{name: value for name, value in row.items() if not name.startswith("validation_")},
                "test_correct": correct,
                "test_samples": samples,
                "test_accuracy": values["accuracy"],
                "test_accuracy_percent": 100 * values["accuracy"],
                "test_binary_cross_entropy": values["binary_cross_entropy"],
                "test_change_vs_baseline_pp": 100 * (correct - baseline_correct[seed]) / samples,
            })
            predictions.extend({
                "seed": seed,
                "method": method,
                "stage": stage,
                "target_reduction": target,
                "dataset_row_id": int(index),
                "true_label": int(label),
                "probability_class_1": float(probability),
                "predicted_label": int(probability > 0.5),
            } for index, label, probability in zip(held_out_indices, labels[0], p[0], strict=True))
    return metrics, predictions


def compression_table(protocol):
    plans = protocol["plans"]
    widths = protocol["architecture"]
    baseline_macs = sum(size_in * size_out for size_in, size_out in zip(widths, widths[1:]))
    baseline = {"target_reduction": 0.0, "actual_reduction": 0.0,
                "widths": widths, "total_parameters": baseline_macs + sum(widths[1:]),
                "dense_multiply_adds_per_example": baseline_macs}
    return [
        {
            "target_reduction": plan["target_reduction"],
            "actual_parameter_reduction": plan["actual_reduction"],
            "hidden_widths": plan["widths"][1:-1],
            "total_parameters": plan["total_parameters"],
            "dense_macs_per_example": plan["dense_multiply_adds_per_example"],
            "theoretical_mac_reduction": (
                (baseline_macs - plan["dense_multiply_adds_per_example"]) / baseline_macs
            ),
        }
        for plan in (baseline, *plans)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Write the lock without scoring test rows.")
    args = parser.parse_args()

    dataset = load_rice()
    fit, validation, held_out, scaler = prepare_partitions(dataset)
    lock = build_lock(_protocol(dataset, fit, validation, held_out.size))
    verify_lock(LOCK_PATH, lock, freeze=args.freeze)
    if args.freeze:
        print(f"Verified protocol lock at {LOCK_PATH}.")
        return

    checkpoints = {}

    def capture(row, params):
        checkpoints[checkpoint_key(row)] = params

    validation_run = run_experiment(
        fit, validation, include_ablations=False, capture_checkpoint=capture
    )
    verify_archives(validation_run)
    print(f"Verified {len(checkpoints)} reproduced checkpoints against the Step 3 archive.",
          flush=True)

    test = neural_inputs(dataset, held_out, scaler)
    rows, predictions = score_checkpoints(validation_run.rows, checkpoints, test, held_out)
    summary = summarize(rows, validation_run.overlap, partition="test")
    for name, values in (
        ("final_test_results.csv", rows),
        ("final_test_predictions.csv", predictions),
        ("final_test_summary.csv", summary),
        ("final_compression.csv", compression_table(lock["locked_step3_protocol"])),
    ):
        _write_csv(TABLES / name, values)

    from .experiment_figures import write_test_figures

    write_test_figures(PROJECT_ROOT / "results" / "figures", rows, summary,
                       summarize(validation_run.rows, validation_run.overlap))
    print(f"Recorded {len(rows)} final test evaluations and {len(predictions)} predictions.")


if __name__ == "__main__":
    main()
