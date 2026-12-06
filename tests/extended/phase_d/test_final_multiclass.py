import json
from itertools import product
from statistics import mean, stdev

import numpy as np
import pytest

from experiments.extended.phase_b.run import checkpoint_id, read_csv
from experiments.extended.phase_b.scoring import METHODS
from experiments.extended.phase_d.checkpoints import (
    PHASE_D, PRIMARY_POLICY, SECONDARY_POLICY, assert_provenance, sha, verified_cache,
)
from experiments.extended.phase_d.evaluation import aggregate, paired_differences, test_metrics as heldout_metrics
from experiments.extended.phase_d.run import write_once
from experiments.extended.pilot import SEEDS, TARGETS


def test_heldout_metrics_count_argmax_and_use_stable_natural_log_ce():
    params = {"W1": np.array([[3.], [1.], [-2.]]), "b1": np.zeros((3, 1))}
    x = np.array([[0., 1000., -1000.]])
    labels = np.array([0, 0, 1])
    result = heldout_metrics(x, labels, params)
    assert result["test_correct"] == 2
    assert result["test_samples"] == 3
    assert result["test_accuracy"] == 2 / 3
    assert result["test_cross_entropy"] == pytest.approx((np.log(3) + 3000) / 3)


def test_checkpoint_lock_is_write_once_and_verifies_model_array_bytes(tmp_path):
    params = {"W1": np.array([[1., 0.]]), "b1": np.array([[0.]])}
    cache = tmp_path / "checkpoints.npz"
    np.savez(cache, **{f"m000_{name}": value for name, value in params.items()})
    lock = {"checkpoint_cache_sha256": sha(cache),
            "checkpoints": [{"slot": "m000", "configuration_id": "m",
                             "parameter_sha256": checkpoint_id(params)}]}
    lockfile = tmp_path / "lock.json"
    write_once(lockfile, lock)
    with pytest.raises(FileExistsError):
        write_once(lockfile, {})
    restored = verified_cache(lock, cache)
    assert checkpoint_id(restored["m"]) == checkpoint_id(params)
    with pytest.raises(ValueError, match="parameters differ"):
        verified_cache({**lock, "checkpoints": [{**lock["checkpoints"][0], "parameter_sha256": "wrong"}]}, cache)
    cache.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="cache bytes differ"):
        verified_cache(lock, cache)


def test_random_draws_are_averaged_before_seed_variability_and_invalid_counts_fail():
    raw = []
    for seed in SEEDS:
        for method in ("apoz", "contribution", "random"):
            for draw in range(5) if method == "random" else ("",):
                count = 50 + seed + (int(draw) if method == "random" else 2 if method == "contribution" else 0)
                raw.append({
                    "dataset": "toy", "method": method, "seed": seed, "draw": str(draw),
                    "stage": "after", "policy": "", "target_parameter_reduction": .6,
                    "actual_parameter_reduction": .59, "test_samples": 100, "test_correct": count,
                    "test_accuracy": count / 100, "test_cross_entropy": 1 - count / 100,
                    "validation_accuracy": count / 100, "validation_cross_entropy": 1 - count / 100,
                    "test_accuracy_change_vs_dense_pp": count - 60,
                    "test_accuracy_difference_vs_apoz_pp": count - 50 - seed,
                    "parameters": 10, "dense_macs_per_sample": 7,
                })
    summary = aggregate(raw)
    row, = [r for r in summary if r["method"] == "random" and r["scope"] == "seed_mean"]
    assert row["seed_count"] == 3
    assert row["masks_per_seed"] == 5
    assert row["test_correct_mean"] == pytest.approx(mean([54, 59, 63]))
    assert row["test_accuracy_seed_sd"] == pytest.approx(stdev([.54, .59, .63]))
    group = [r for r in summary if r["method"] == "random" and r["scope"] == "seed"]
    assert [r["within_seed_mask_accuracy_sd_pp"] for r in group] == pytest.approx([stdev(range(5))] * 3)
    paired = paired_differences(summary)
    assert len(paired) == 4
    assert all(p["test_contribution_minus_apoz_pp"] == 2 for p in paired)
    assert paired[-1]["test_seed_sd_pp"] == 0
    with pytest.raises(ValueError, match="five distinct"):
        aggregate(raw[:-1])


def test_published_phase_d_lock_scoring_receipt_and_no_diagnostic_endpoint():
    lockfile = PHASE_D / "final_locked_protocol.json"
    lock = json.loads(lockfile.read_text())
    receipt = json.loads((PHASE_D / "test_dataset_integrity.json").read_text())
    assert lock["frozen_at_utc"] < receipt["scoring_started_at_utc"]
    assert receipt["verified_lock_sha256"] == sha(lockfile)
    assert not lock["test_predictions_made_at_freeze"]
    assert_provenance(lock["input_sha256"])
    assert len({r["configuration_id"] for r in lock["checkpoints"]}) == 366
    assert max(r["epochs_this_stage"] for r in lock["checkpoints"] if r["stage"] == "after") == 20
    for data in receipt["reserved_partitions"].values():
        assert data["partition_row_id_overlap"] == 0 and data["fit_only_scaler_exactly_reproduced"]
        assert not data["test_used_for_training_or_selection"]


def test_published_test_output_covers_lock_and_keeps_seed_pairing_exact():
    dense = read_csv(PHASE_D / "dense_test_baselines.csv")
    pruned = read_csv(PHASE_D / "final_method_test_results.csv")
    scratch = read_csv(PHASE_D / "scratch_test_comparison.csv")
    assert (len(dense), len(pruned), len(scratch)) == (6, 324, 36)
    lookup = {(r["dataset"], int(r["seed"]), float(r["target_parameter_reduction"]),
               r["method"], r["stage"], r["draw"]): r for r in pruned}
    assert len(lookup) == len(pruned)
    ds = ("optdigits", "letter")
    for dataset, seed, target, stage, method in product(ds, SEEDS, TARGETS, ("before", "after"), METHODS):
        for draw in map(str, range(5)) if method == "random" else ("",):
            assert (dataset, seed, target, method, stage, draw) in lookup
    dense_counts = {(r["dataset"], r["seed"]): int(r["test_correct"]) for r in dense}
    for row in dense + pruned + scratch:
        n = int(row["test_samples"])
        count = int(row["test_correct"])
        assert n == {"optdigits": 1797, "letter": 4000}[row["dataset"]]
        assert float(row["test_accuracy"]) == count / n
        assert float(row["test_accuracy_change_vs_dense_pp"]) == (
            100 * (count - dense_counts[row["dataset"], row["seed"]]) / n
        )
        if row["stage"] != "dense":
            stage = "after" if row["stage"] == "scratch" else row["stage"]
            key = row["dataset"], int(row["seed"]), float(row["target_parameter_reduction"]), "apoz", stage, ""
            assert float(row["test_accuracy_difference_vs_apoz_pp"]) == (
                100 * (count - int(lookup[key]["test_correct"])) / n
            )
    assert {r["policy"] for r in scratch} == {PRIMARY_POLICY, SECONDARY_POLICY}
    paired = read_csv(PHASE_D / "paired_test_differences.csv")
    assert len(paired) == 48
    for dataset, target, stage in product(ds, TARGETS, ("before", "after")):
        group = [r for r in paired if (r["dataset"], float(r["target_parameter_reduction"]), r["stage"])
                 == (dataset, target, stage)]
        values = []
        for seed in SEEDS:
            a = lookup[dataset, seed, target, "apoz", stage, ""]
            b = lookup[dataset, seed, target, "contribution", stage, ""]
            values.append(100 * (int(b["test_correct"]) - int(a["test_correct"])) / int(a["test_samples"]))
        row, = [r for r in group if r["scope"] == "seed_mean"]
        assert float(row["test_contribution_minus_apoz_pp"]) == pytest.approx(mean(values))
        assert float(row["test_seed_sd_pp"]) == pytest.approx(stdev(values))
