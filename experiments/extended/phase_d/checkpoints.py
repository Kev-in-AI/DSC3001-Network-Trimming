"""Reconstruct and validate every Phase D checkpoint before held-out scoring."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.extended.phase_b.run import (
    checkpoint_id, make_run_protocol, normalize, read_csv, reproduce_checkpoints,
)
from experiments.extended.phase_b.scoring import METHODS, compact_for_score, incoming_l2, random_ranks, taylor_scores
from experiments.extended.phase_c.diagnostics import scratch_schedules, verify_point
from experiments.extended.pilot import OUTPUT_DIR, SCHEDULES, SEEDS, TARGETS, _complexity
from src.data import PROJECT_ROOT
from src.extended.data import DATA_DIR, SOURCES, load_development
from src.extended.model import evaluate_splits, initialize, train
from src.extended.pruning import score_layers
from src.pruning import proportional_plans

PHASE_B = OUTPUT_DIR / "phase_b"
PHASE_C = OUTPUT_DIR / "phase_c"
PHASE_D = OUTPUT_DIR / "phase_d"
CACHE = "phase_d_checkpoints.npz"
PRIMARY_POLICY = "same_baseline_epochs"
SECONDARY_POLICY = "matched_training_macs"
ARCHIVES = (
    OUTPUT_DIR / "dataset_manifest.json", OUTPUT_DIR / "selected_architectures.json",
    OUTPUT_DIR / "capacity_pilot.csv", OUTPUT_DIR / "pilot_protocol.json",
    OUTPUT_DIR / "initial_pruning_validation.csv",
    PHASE_B / "pruning_methods_protocol.json", PHASE_B / "checkpoint_reproduction.csv",
    PHASE_B / "method_comparison_validation.csv", PHASE_B / "method_comparison_summary.csv",
    PHASE_C / "diagnostic_protocol.json", PHASE_C / "direct_compact_training.csv",
    PHASE_C / "importance_damage_correlations.csv", PHASE_C / "finetuning_recovery_curves.csv",
    PHASE_C / "cpu_latency.csv",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs_hashes():
    phase_d_code = sorted(Path(__file__).resolve().parent.glob("*.py"))
    paths = (*ARCHIVES, *phase_d_code, PROJECT_ROOT / "requirements.txt",
             PROJECT_ROOT / "src" / "model.py", PROJECT_ROOT / "src" / "data.py",
             PROJECT_ROOT / "original" / "pruning_algorithms.ipynb",
             *(DATA_DIR / source.archive for source in SOURCES.values()))
    return {str(path.relative_to(PROJECT_ROOT)): sha(path) for path in paths}


def assert_provenance(hashes):
    for filename, expected in hashes.items():
        if sha(PROJECT_ROOT / filename) != expected:
            raise ValueError(f"Locked input changed: {filename}")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _point_matches(point, reference):
    for key, value in point.items():
        if str(value) != reference[key]:
            raise ValueError(f"Scratch checkpoint differs from Phase C for {key}.")


def config_key(dataset, seed, method, target, stage, draw="", policy=""):
    return f"{dataset}/{seed}/{method}/{round(target * 100)}/{stage}/{draw or '-'}/{policy or '-'}"


def rebuild():
    datasets = {name: load_development(name) for name in SOURCES}
    selections = _read_json(OUTPUT_DIR / "selected_architectures.json")["datasets"]
    phase_b = _read_json(PHASE_B / "pruning_methods_protocol.json")
    phase_c = _read_json(PHASE_C / "diagnostic_protocol.json")
    if normalize(make_run_protocol(datasets, selections)) != phase_b:
        raise ValueError("Archived splits, source or environment failed Phase B verification.")
    if phase_c["phase_b_settings"] != phase_b or phase_b["test_evaluated"] or phase_c["test_evaluated"]:
        raise ValueError("Phase A–C protocol boundary mismatch.")
    for path, digest in phase_c["source_sha256"].items():
        if sha(PROJECT_ROOT / path) != digest:
            raise ValueError(f"Phase C source differs: {path}")
    for name, digest in phase_c["verified_phase_b_archive_sha256"].items():
        if sha(PHASE_B / name) != digest:
            raise ValueError(f"Phase B archive differs: {name}")

    capacity = {(r["dataset"], r["capacity"], int(r["seed"])): r
                for r in read_csv(OUTPUT_DIR / "capacity_pilot.csv")}
    dense_hashes = {(r["dataset"], int(r["seed"])): r["sha256"]
                    for r in read_csv(PHASE_B / "checkpoint_reproduction.csv")}
    pruned = defaultdict(list)
    for row in read_csv(PHASE_B / "method_comparison_validation.csv"):
        pruned[row["dataset"], int(row["seed"]), float(row["target_parameter_reduction"])].append(row)
    scratch = {(r["dataset"], int(r["seed"]), float(r["target_parameter_reduction"]), r["policy"]): r
               for r in read_csv(PHASE_C / "direct_compact_training.csv")}
    entries, arrays = [], {}

    def save(params, point, dataset, seed, method, stage, widths, epochs, target=0., draw="", policy="",
             retained=None):
        identifier = f"m{len(entries):03}"
        key = config_key(dataset, seed, method, target, stage, draw, policy)
        arrays.update({f"{identifier}_{name}": value for name, value in params.items()})
        complexity = _complexity(params)
        dense_widths = selections[dataset]["widths"]
        dense_macs = sum(a * b for a, b in zip(dense_widths, dense_widths[1:]))
        dense_parameters = dense_macs + sum(dense_widths[1:])
        entries.append({
            "slot": identifier, "configuration_id": key, "dataset": dataset, "seed": seed,
            "method": method, "stage": stage, "target_parameter_reduction": target, "draw": draw,
            "policy": policy, "role": "secondary" if policy == SECONDARY_POLICY else
            "reference" if stage == "dense" else "primary",
            "widths": list(widths), "epochs_this_stage": epochs, **complexity,
            "actual_parameter_reduction": (dense_parameters - complexity["parameters"]) / dense_parameters,
            "actual_dense_mac_reduction": (dense_macs - complexity["dense_macs_per_sample"]) / dense_macs,
            "parameter_sha256": checkpoint_id(params), "retained_original_neuron_ids": retained,
            **{k: v for k, v in point.items() if k != "epoch"},
        })

    for dataset, data in datasets.items():
        selection = selections[dataset]
        widths = selection["widths"]
        initial, _ = reproduce_checkpoints(dataset, data, selection, capacity)
        baseline, fine_tune = SCHEDULES[dataset]
        for seed in SEEDS:
            params = initial[selection["selected_capacity"], seed]
            digest = dense_hashes[dataset, seed]
            if checkpoint_id(params) != digest:
                raise ValueError("Dense weights differ from Phase B checkpoint hash.")
            point = evaluate_splits(data.fit, data.validation, params)
            save(params, point, dataset, seed, "unpruned", "dense", widths, baseline.epochs)
            scores = {**score_layers(data.fit[0], params), "incoming_l2": incoming_l2(params),
                      "taylor": taylor_scores(*data.fit, params)}
            for plan in proportional_plans(widths, TARGETS):
                target = plan.target_reduction
                group = pruned[dataset, seed, target]
                observed = {(r["method"], r["draw"]) for r in group}
                required = {(method, "") for method in METHODS if method != "random"}
                required |= {("random", str(draw)) for draw in phase_b["random"]["draw_ids"]}
                if observed != required or len(group) != len(required):
                    raise ValueError("Missing, duplicate or unexpected Phase B configurations.")
                for row in group:
                    method, draw = row["method"], row["draw"]
                    if row["checkpoint_sha256"] != digest or json.loads(row["compact_widths"]) != list(plan.widths):
                        raise ValueError("Physical widths or shared checkpoint differ from Phase B.")
                    ranks = scores[method] if method != "random" else random_ranks(
                        widths[1:-1], uci_id=SOURCES[dataset].uci_id, seed=seed,
                        target_percent=round(target * 100), draw=int(draw),
                    )
                    compact, retained = compact_for_score(params, ranks, plan, method)
                    kept = [ids.tolist() for ids in retained]
                    if kept != json.loads(row["retained_original_neuron_ids"]):
                        raise ValueError("Neuron selection differs from Phase B.")
                    before = evaluate_splits(data.fit, data.validation, compact)
                    verify_point(before, row, "before")
                    save(compact, before, dataset, seed, method, "before", plan.widths, 0,
                         target, draw, retained=kept)
                    tuned, history = train(data.fit, data.validation, compact, fine_tune, batch_seed=2000 + seed)
                    verify_point(history[-1], row, "after")
                    save(tuned, history[-1], dataset, seed, method, "after", plan.widths,
                         fine_tune.epochs, target, draw, retained=kept)
                for policy, schedule in scratch_schedules(widths, plan.widths, baseline, fine_tune).items():
                    reference = scratch[dataset, seed, target, policy]
                    if json.loads(reference["compact_widths"]) != list(plan.widths):
                        raise ValueError("Scratch dimensions differ from Phase C.")
                    trained, history = train(
                        data.fit, data.validation, initialize(plan.widths, seed), schedule, batch_seed=1000 + seed,
                    )
                    _point_matches(history[-1], reference)
                    save(trained, history[-1], dataset, seed, "scratch", "scratch", plan.widths,
                         schedule.epochs, target, policy=policy)
            print(f"{dataset} seed {seed}: all model and selection replay checks passed", flush=True)

    if len({entry["configuration_id"] for entry in entries}) != len(entries) or len(entries) != 366:
        raise ValueError("Expected 6 dense, 324 pruned-stage and 36 scratch models.")
    return phase_b, phase_c, datasets, entries, arrays


def verified_cache(lock, path):
    """Load and verify all array keys and parameter digests before opening test data."""
    if sha(path) != lock["checkpoint_cache_sha256"]:
        raise ValueError("Checkpoint cache bytes differ from the frozen protocol.")
    with np.load(path, allow_pickle=False) as cache:
        arrays = {}
        for entry in lock["checkpoints"]:
            prefix = entry["slot"] + "_"
            model = {key.removeprefix(prefix): cache[key] for key in cache.files if key.startswith(prefix)}
            if checkpoint_id(model) != entry["parameter_sha256"]:
                raise ValueError("Checkpoint parameters differ from the frozen protocol.")
            arrays[entry["configuration_id"]] = model
    return arrays
