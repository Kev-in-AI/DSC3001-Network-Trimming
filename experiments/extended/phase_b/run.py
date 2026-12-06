"""Replay the multiclass lock and compare five structured pruning methods."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median, stdev
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.extended.pilot import (
    OUTPUT_DIR, SCHEDULES, SEEDS, TARGETS, _complexity, _csv, _freeze, _protocol,
    _timed_train, run_pruning,
)
from src.data import PROJECT_ROOT
from src.extended.data import DATA_DIR, SOURCES, load_development
from src.extended.model import evaluate_splits, hidden_activations, initialize
from src.extended.pruning import check_compaction
from src.pruning import apoz_scores, contribution_scores, proportional_plans

from .analysis import selection_overlap, summarize
from .scoring import (
    METHODS, RANDOM_DRAWS, RANDOM_ROOT, compact_for_score, incoming_l2, random_ranks, taylor_scores,
)

ARCHIVES = ("capacity_pilot.csv", "dataset_manifest.json", "selected_architectures.json",
            "pilot_protocol.json", "initial_pruning_validation.csv")
REPEATS = 9


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def normalize(value):
    return json.loads(json.dumps(value, allow_nan=False))


def checkpoint_id(params):
    """Hash each named array's shape, dtype, and canonical little-endian bytes."""
    digest = hashlib.sha256()
    for name, value in sorted(params.items()):
        canonical = value.astype("<f8", copy=False)
        digest.update(json.dumps([name, canonical.shape, "<f8"]).encode())
        digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def make_run_protocol(datasets, selections):
    settings = _protocol()
    if normalize(settings) != json.loads((OUTPUT_DIR / "pilot_protocol.json").read_text()):
        raise ValueError("Environment or archived Phase A implementation does not match its protocol.")
    manifest = {name: data.manifest for name, data in datasets.items()}
    if normalize(manifest) != json.loads((OUTPUT_DIR / "dataset_manifest.json").read_text()):
        raise ValueError("Data or split differs from the Phase A manifest.")
    return {
        "scope": "Phase B paired structured-neuron validation comparison",
        "test_evaluated": False,
        "phase_a_settings": settings,
        "phase_a_artifact_sha256": {
            name: hashlib.sha256((OUTPUT_DIR / name).read_bytes()).hexdigest() for name in ARCHIVES
        },
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
        },
        "selected_architectures": selections,
        "methods": {
            **settings["scores"],
            "random": "Uniform random ordering of original hidden IDs independently per layer.",
            "incoming_l2": "Euclidean norm of each hidden neuron's incoming weight row, excluding bias.",
            "taylor": "Mean_i(abs(a_ji * dCE_i/da_ji)) on post-ReLU activations; divide once by fit size.",
        },
        "random": {
            "draws_per_checkpoint_per_budget": RANDOM_DRAWS,
            "rng": "NumPy PCG64, independent SeedSequence([root, UCI id, init seed, target percent, draw]).",
            "root": RANDOM_ROOT,
            "draw_ids": list(range(RANDOM_DRAWS)),
        },
        "taylor_batch_size": 256,
        "paired_summary": "Average random masks within checkpoint and budget first; compute paired "
        "accuracy differences against that checkpoint's APoZ in percentage points. Report mean and "
        "sample SD across the three init seeds. Rank by mean accuracy with alphabetical display tie-break.",
        "timing": "perf_counter_ns, one warmup and nine interleaved calls per checkpoint, "
        "single BLAS thread; score generation only. APoZ and contribution each include their own "
        "fit forward pass. Random times one 20%-target draw including RNG setup, representative "
        "because the complete permutation is quota-independent. Taylor includes the fit forward "
        "and activation backward passes. Excludes ranking, compaction, metrics, and fine-tuning.",
    }


def _archived_signature(row):
    return {
        key: json.dumps(value) if isinstance(value, (list, tuple)) else str(value)
        for key, value in row.items() if key != "fine_tune_seconds"
    }


def verify_archive(replayed, archived):
    """Require agreement on every recorded field apart from wall time."""
    if [_archived_signature(row) for row in replayed] != [
        {key: value for key, value in row.items() if key != "fine_tune_seconds"}
        for row in archived
    ]:
        raise ValueError("Phase A pruning metrics or retained IDs failed exact replay.")


def reproduce_checkpoints(dataset, data, selection, archived_capacity):
    capacity = selection["selected_capacity"]
    widths = selection["widths"]
    checkpoints, records = {}, {}
    for seed in SEEDS:
        record = archived_capacity[dataset, capacity, seed]
        if widths != json.loads(record["widths"]):
            raise ValueError("Selected dimensions differ from archived capacity run.")
        params, history, seconds = _timed_train(
            data, initialize(widths, seed), SCHEDULES[dataset][0], 1000 + seed
        )
        if any(str(value) != record[key] for key, value in history[-1].items()):
            raise ValueError("Unpruned checkpoint does not reproduce the capacity archive.")
        checkpoints[capacity, seed] = params
        records[seed] = {"sha256": checkpoint_id(params), "baseline_replay_seconds": seconds}
    return checkpoints, records


def _score_functions(dataset, data, params, seed, hidden):
    features, labels = data.fit
    return {
        "apoz": lambda: tuple(apoz_scores(a) for a in hidden_activations(features, params)),
        "contribution": lambda: tuple(
            contribution_scores(a, params[f"W{layer + 1}"])
            for layer, a in enumerate(hidden_activations(features, params), start=1)
        ),
        "random": lambda: random_ranks(hidden, uci_id=SOURCES[dataset].uci_id, seed=seed,
                                       target_percent=20, draw=0),
        "incoming_l2": lambda: incoming_l2(params),
        "taylor": lambda: taylor_scores(features, labels, params),
    }


def time_scores(dataset, data, params, seed, hidden):
    scores, samples = {}, {method: [] for method in METHODS}
    functions = _score_functions(dataset, data, params, seed, hidden)
    for function in functions.values():
        function()
    for repeat in range(REPEATS):
        offset = repeat % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            start = perf_counter_ns()
            scores[method] = functions[method]()
            samples[method].append((perf_counter_ns() - start) / 1e6)
    costs = [{
        "dataset": dataset, "seed": seed, "method": method, "repeats": REPEATS,
        "score_ms_median": median(times), "score_ms_sample_sd": stdev(times),
        "score_ms_samples": times,
    } for method, times in samples.items()]
    return scores, costs


def run_new_method(dataset, data, params, score, plan, seed, method, draw, case):
    compact, retained = compact_for_score(params, score, plan, method)
    counts = _complexity(compact)
    if (
        counts["parameters"] != case["parameters"]
        or counts["dense_macs_per_sample"] != case["dense_macs_per_sample"]
        or [len(ids) for ids in retained] != list(plan.widths[1:-1])
    ):
        raise ValueError("Compact model differs from the archived physical budget.")
    error = check_compaction(data.fit[0], params, compact, retained)
    before = evaluate_splits(data.fit, data.validation, compact)
    _, history, seconds = _timed_train(data, compact, SCHEDULES[dataset][1], 2000 + seed)
    # Start with the matched Phase A row to preserve metadata and field ordering.
    return {
        **case,
        "method": method,
        "retained_original_neuron_ids": [indices.tolist() for indices in retained],
        "masked_vs_compact_fit_max_logit_error": error,
        "fine_tune_seconds": seconds,
        **{f"before_{key}": value for key, value in before.items()},
        **{f"after_{key}": value for key, value in history[-1].items() if key != "epoch"},
        "draw": draw,
        "checkpoint_sha256": case["checkpoint_sha256"],
        "result_source": "phase_b",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "phase_b")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out == OUTPUT_DIR or out in OUTPUT_DIR.parents:
        raise ValueError("Use a separate Phase B output directory.")
    out.mkdir(parents=True, exist_ok=True)
    datasets = {name: load_development(name, DATA_DIR) for name in SOURCES}
    selections = json.loads((OUTPUT_DIR / "selected_architectures.json").read_text())["datasets"]
    capacity = {
        (row["dataset"], row["capacity"], int(row["seed"])): row
        for row in read_csv(OUTPUT_DIR / "capacity_pilot.csv")
    }
    archived = read_csv(OUTPUT_DIR / "initial_pruning_validation.csv")
    rows, costs, records = [], [], {}
    with threadpool_limits(limits=1, user_api="blas"):
        protocol = make_run_protocol(datasets, selections)
        _freeze(out / "pruning_methods_protocol.json", protocol)
        for dataset, data in datasets.items():
            selection = selections[dataset]
            widths = selection["widths"]
            checkpoints, records[dataset] = reproduce_checkpoints(dataset, data, selection, capacity)
            reproduced = run_pruning(dataset, data, selection, checkpoints, [])
            previous = [row for row in archived if row["dataset"] == dataset]
            verify_archive(reproduced, previous)
            print(f"{dataset}: all 18 Phase A pruning rows reproduced exactly (except timing)", flush=True)
            cases = {}
            for rebuilt, source in zip(reproduced, previous, strict=True):
                row = {
                    **rebuilt, "fine_tune_seconds": float(source["fine_tune_seconds"]),
                    "draw": "", "checkpoint_sha256": records[dataset][rebuilt["seed"]]["sha256"],
                    "result_source": "phase_a_verified_reuse",
                }
                rows.append(row)
                if row["method"] == "apoz":
                    cases[row["seed"], row["target_parameter_reduction"]] = row

            for seed in SEEDS:
                params = checkpoints[selection["selected_capacity"], seed]
                scores, timing = time_scores(dataset, data, params, seed, widths[1:-1])
                costs.extend(timing)
                for plan in proportional_plans(widths, TARGETS):
                    target = plan.target_reduction
                    case = cases[seed, target]
                    for method, rank, draw in [
                        ("incoming_l2", scores["incoming_l2"], ""),
                        ("taylor", scores["taylor"], ""),
                        *(("random", random_ranks(
                            widths[1:-1], uci_id=SOURCES[dataset].uci_id, seed=seed,
                            target_percent=round(target * 100), draw=i
                        ), i) for i in range(RANDOM_DRAWS)),
                    ]:
                        rows.append(run_new_method(
                            dataset, data, params, rank, plan, seed, method, draw, case,
                        ))
                print(f"{dataset} seed {seed}: completed three budgets with all new methods", flush=True)
    # Checkpoint time varies and is recorded outside the immutable protocol.
    _csv(out / "checkpoint_reproduction.csv", [
        {"dataset": name, "seed": seed, **record}
        for name, seeds in records.items() for seed, record in seeds.items()
    ])
    summary, random = summarize(rows)
    _csv(out / "method_comparison_validation.csv", rows)
    _csv(out / "method_comparison_summary.csv", summary)
    _csv(out / "random_pruning_variability.csv", random)
    _csv(out / "method_selection_overlap.csv", selection_overlap(rows))
    _csv(out / "method_scoring_cost.csv", costs)

    from .figures import write_figures
    write_figures(out, summary)


if __name__ == "__main__":
    main()
