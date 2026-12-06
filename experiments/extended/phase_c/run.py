"""Validation-only diagnostics against the archived Phase A and B experiments."""

import argparse
import hashlib
import json
import platform
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.extended.pilot import OUTPUT_DIR, SCHEDULES, SEEDS, _csv, _freeze
from experiments.extended.phase_b.run import checkpoint_id, make_run_protocol, normalize, read_csv, reproduce_checkpoints
from experiments.extended.phase_b.scoring import METHODS
from src.data import PROJECT_ROOT
from src.extended.data import SOURCES, load_development
from src.extended.model import forward_logits
from src.model import parameter_metrics
from src.pruning import compact_network

from .diagnostics import correlations, neuron_damage, recovery, scratch_schedules, train_scratch, training_macs_per_example

PHASE_B = OUTPUT_DIR / "phase_b"
PHASE_C = OUTPUT_DIR / "phase_c"
BATCH_SIZES = (1, 64, 256)
REPEATS = 25
CALLS = 20


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_phase_b_replay(replayed):
    """Match every scientific output; clock timing is recorded independently."""
    for name in ("pruning_methods_protocol.json", "method_comparison_summary.csv",
                 "method_selection_overlap.csv", "random_pruning_variability.csv"):
        if (PHASE_B / name).read_bytes() != (replayed / name).read_bytes():
            raise ValueError(f"Phase B replay mismatch: {name}")
    for name, time in (("method_comparison_validation.csv", "fine_tune_seconds"),
                       ("checkpoint_reproduction.csv", "baseline_replay_seconds")):
        def stable(directory):
            return [{k: v for k, v in r.items() if k != time} for r in read_csv(directory / name)]
        if stable(PHASE_B) != stable(replayed):
            raise ValueError(f"Phase B replay mismatch: {name}")


def hardware():
    info = {"platform": platform.platform(), "architecture": platform.machine()}
    if platform.system() == "Darwin":
        result = subprocess.run(["system_profiler", "SPHardwareDataType"], capture_output=True,
                                text=True, check=False)
        for line in result.stdout.splitlines():
            name, _, value = line.strip().partition(": ")
            if name in {"Chip", "Model Identifier", "Total Number of Cores"}:
                info[name] = value
    return info


def _protocol(cpu):
    old_protocol = json.loads((PHASE_B / "pruning_methods_protocol.json").read_text())
    return {
        "scope": "Phase C fit-only removal damage, fit/validation recovery and scratch comparisons",
        "test_evaluated": False,
        "holdout_handling": "Archived data loader reconstructs the pre-existing Letter split using "
        "its existing stratification procedure. No holdout arrays or predictions are exposed "
        "to diagnostics. Digits official test labels are not parsed.",
        "phase_b_settings": old_protocol,
        "verified_phase_b_archive_sha256": {
            name: sha(PHASE_B / name) for name in (
                "pruning_methods_protocol.json", "method_comparison_summary.csv",
                "method_selection_overlap.csv", "random_pruning_variability.csv",
                "method_comparison_validation.csv", "checkpoint_reproduction.csv",
            )
        },
        "source_sha256": {str(p.relative_to(PROJECT_ROOT)): sha(p)
                          for p in sorted(Path(__file__).resolve().parent.glob("*.py"))},
        "ablation": "Disable one post-ReLU activation for all fit rows; hold weights and other "
        "activation rules fixed. Signed damage equals ablated CE minus dense CE.",
        "correlations": "Within dataset, seed, hidden layer; average ranks for ties; blank when "
        "constant; descriptive mean and sample SD across defined seeds; APoZ importance = 1 - APoZ.",
        "recovery": {
            "target": 0.6, "random_draw": 0, "random_rule": "Fixed smallest archived draw ID, no metric selection.",
            "phase_b_endpoint_epochs": {name: schedules[1].epochs for name, schedules in SCHEDULES.items()},
            "continuation_epochs": 200,
            "schedule": "One continuous Adam run with archived schedule and batch seed, changing "
            "only max epochs. Exact fit/validation comparisons at start and archived endpoint. "
            "Later epochs are diagnostic, with no stopping epoch selected.",
        },
        "scratch": {
            "same_baseline_epochs": "Original baseline schedule and seed on smaller widths.",
            "matched_training_macs": "Round epochs to nearest integer to match dense baseline plus "
            "archived fine-tuning affine MAC budget. Same compact baseline LR and seed throughout.",
            "mac_formula": "Per example/epoch: 3 * sum(affine weights) - first affine weights. "
            "Includes forward, weight-gradient and hidden backprop MACs. Excludes first input "
            "gradient (not computed), nonlinearities, biases, optimizer, scoring and validation.",
            "wall_times": "Phase C scratch and archived dense+fine-tune use the same timing "
            "boundaries of the shared trainer, but come from different runs. Pruned path omits scoring.",
        },
        "latency": {
            "hardware": cpu, "thread_count": 1, "batches": BATCH_SIZES, "warmup": 25, "repeats": REPEATS,
            "calls_per_repeat": CALLS, "seed": 2, "method": "APoZ archived pre-fine-tune for each budget",
            "timed_operation": "Warm in-memory fit input. Forward logits and top-1 argmax, synchronous "
            "NumPy CPU. Randomized stable measurement order, excludes preprocessing and I/O.",
        },
    }


def recovery_rows(dataset, data, params, reference):
    seed = int(reference["seed"])
    schedule = SCHEDULES[dataset][1]
    curve, seconds = recovery(data, params, reference, schedule)
    start = curve[0]
    return [{
        "dataset": dataset, "seed": seed, "method": reference["method"], "draw": reference["draw"],
        "checkpoint_sha256": reference["checkpoint_sha256"],
        "actual_parameter_reduction": float(reference["actual_parameter_reduction"]),
        "archived_endpoint_epoch": schedule.epochs,
        "archive_endpoint_verified": True,
        "diagnostic_continuation": point["epoch"] > schedule.epochs,
        **point,
        "validation_improvement_pp": 100 * (point["validation_accuracy"] - start["validation_accuracy"]),
        "validation_ce_change": point["validation_cross_entropy"] - start["validation_cross_entropy"],
        "full_trajectory_training_seconds": seconds,
    } for point in curve]


def direct_rows(dataset, data, group, checkpoint_time):
    original = group[0]
    seed = int(original["seed"])
    baseline, ft = SCHEDULES[dataset]
    full, compact = [json.loads(original[key]) for key in ("full_widths", "compact_widths")]
    full_macs, compact_macs = [training_macs_per_example(w) for w in (full, compact)]
    cases = defaultdict(list)
    for row in group:
        cases[row["method"]].append(row)
    n = len(data.fit[1])
    pruned_macs = n * (full_macs * baseline.epochs + compact_macs * ft.epochs)
    rows = []
    for policy, schedule in scratch_schedules(full, compact, baseline, ft).items():
        metrics, point, seconds = train_scratch(data, compact, schedule, seed)
        if metrics["total_parameters"] != int(original["parameters"]):
            raise ValueError("Direct model does not match Phase B parameter count.")
        cost = n * compact_macs * schedule.epochs
        row = {
            "dataset": dataset, "seed": seed, "target_parameter_reduction": float(original["target_parameter_reduction"]),
            "actual_parameter_reduction": float(original["actual_parameter_reduction"]),
            "compact_widths": compact, "parameters": metrics["total_parameters"],
            "dense_macs_per_sample": metrics["dense_multiply_adds_per_example"],
            "policy": policy, "batch_seed": 1000 + seed, "learning_rate": schedule.learning_rate,
            **point, "scratch_training_seconds": seconds, "scratch_training_macs": cost,
            "pruned_path_training_macs": pruned_macs, "scratch_to_pruned_training_mac_ratio": cost / pruned_macs,
        }
        for method in METHODS:
            outcomes = cases[method]
            row[f"{method}_pruned_then_tuned_validation_accuracy"] = mean(
                float(r["after_validation_accuracy"]) for r in outcomes)
            row[f"{method}_pruned_then_tuned_validation_cross_entropy"] = mean(
                float(r["after_validation_cross_entropy"]) for r in outcomes)
            row[f"{method}_pruned_then_tuned_archived_seconds"] = checkpoint_time + mean(
                float(r["fine_tune_seconds"]) for r in outcomes)
            row[f"scratch_minus_{method}_validation_pp"] = 100 * (
                point["validation_accuracy"] - row[f"{method}_pruned_then_tuned_validation_accuracy"]
            )
        rows.append(row)
    return rows


def latency(dataset, data, params, groups, cpu):
    networks = [(0., 0., params)]
    for target, rows in sorted(groups.items()):
        reference = next(row for row in rows if row["method"] == "apoz")
        compact = compact_network(params, json.loads(reference["retained_original_neuron_ids"]))
        networks.append((target, float(reference["actual_parameter_reduction"]), compact))
    inputs = {n: np.ascontiguousarray(data.fit[0][:, :n]) for n in BATCH_SIZES}
    cases = []
    for target, actual, network in networks:
        for n, sample in inputs.items():
            cases.append((target, actual, network, n, sample, []))

    def predict(network, sample):
        return forward_logits(sample, network)[0].argmax(axis=0)

    for _, _, network, _, sample, _ in cases:
        for _ in range(25):
            predict(network, sample)
    rng = np.random.default_rng(90426)
    for _ in range(REPEATS):
        for index in rng.permutation(len(cases)):
            _, _, network, _, sample, times = cases[index]
            start = perf_counter_ns()
            for _ in range(CALLS):
                predict(network, sample)
            times.append((perf_counter_ns() - start) / CALLS / 1000)
    return [{
        "dataset": dataset, "seed": 2, "target_parameter_reduction": target,
        "actual_parameter_reduction": actual, "batch_size": n, "repeats": REPEATS,
        "calls_per_repeat": CALLS, "dense_macs_per_sample": parameter_metrics(network)["weights"],
        "median_us_per_batch": float(np.median(times)), "p10_us_per_batch": float(np.quantile(times, .1)),
        "p90_us_per_batch": float(np.quantile(times, .9)), "hardware": cpu.get("Chip", cpu["architecture"]),
    } for target, actual, network, n, _, times in cases]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-b-replay", required=True, type=Path)
    parser.add_argument("--output-dir", default=PHASE_C, type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if (out == PHASE_B or PHASE_B in out.parents
            or (OUTPUT_DIR in out.parents and out != PHASE_C) or out == OUTPUT_DIR or out in OUTPUT_DIR.parents):
        raise ValueError("Use the Phase C directory or a separate working directory.")
    out.mkdir(parents=True, exist_ok=True)
    verify_phase_b_replay(args.phase_b_replay)
    datasets = {name: load_development(name) for name in SOURCES}
    selections = json.loads((OUTPUT_DIR / "selected_architectures.json").read_text())["datasets"]
    capacity = {(r["dataset"], r["capacity"], int(r["seed"])): r
                for r in read_csv(OUTPUT_DIR / "capacity_pilot.csv")}
    expected = {(r["dataset"], int(r["seed"])): r
                for r in read_csv(PHASE_B / "checkpoint_reproduction.csv")}
    archived = defaultdict(list)
    for row in read_csv(PHASE_B / "method_comparison_validation.csv"):
        archived[row["dataset"], int(row["seed"]), float(row["target_parameter_reduction"])].append(row)
    cpu = hardware()
    damage, curves, scratch, inference = [], [], [], []
    checkpoints = {}
    with threadpool_limits(limits=1, user_api="blas"):
        b_protocol = json.loads((PHASE_B / "pruning_methods_protocol.json").read_text())
        if normalize(make_run_protocol(datasets, selections)) != b_protocol:
            raise ValueError("Archived Phase B source, splits or environment differ.")
        _freeze(out / "diagnostic_protocol.json", _protocol(cpu))
        for dataset, data in datasets.items():
            selection = selections[dataset]
            params, _ = reproduce_checkpoints(dataset, data, selection, capacity)
            checkpoints[dataset] = params
            for seed in SEEDS:
                model = params[selection["selected_capacity"], seed]
                record = expected[dataset, seed]
                digest = checkpoint_id(model)
                if digest != record["sha256"]:
                    raise ValueError("Dense weights differ from Phase B.")
                damage.extend({"dataset": dataset, "seed": seed, "checkpoint_sha256": digest, **row}
                              for row in neuron_damage(data.fit, model))
                for reference in archived[dataset, seed, .6]:
                    if reference["draw"] in ("", "0"):
                        curves.extend(recovery_rows(dataset, data, model, reference))
                for target in (.2, .4, .6):
                    scratch.extend(direct_rows(dataset, data, archived[dataset, seed, target],
                                               float(record["baseline_replay_seconds"])))
                print(f"{dataset}, seed {seed}: damage, 200-epoch recovery and scratch runs complete", flush=True)
        for dataset, data in datasets.items():
            inference.extend(latency(
                dataset, data, checkpoints[dataset][selections[dataset]["selected_capacity"], 2],
                {target: archived[dataset, 2, target] for target in (.2, .4, .6)}, cpu,
            ))
    summary = correlations(damage)
    for name, values in (
        ("per_neuron_removal_damage.csv", damage), ("importance_damage_correlations.csv", summary),
        ("finetuning_recovery_curves.csv", curves), ("direct_compact_training.csv", scratch),
        ("cpu_latency.csv", inference),
    ):
        _csv(out / name, values)

    from .figures import write_figures
    write_figures(out, summary, curves, scratch, inference)


if __name__ == "__main__":
    main()
