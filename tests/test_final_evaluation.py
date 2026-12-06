import json
from collections import defaultdict
from itertools import product
from statistics import mean, stdev

import numpy as np
import pytest

from src.data import PROJECT_ROOT
from src.experiments import PRIMARY, SEEDS, STAGES, TARGETS
from src.final_evaluation import _read_csv, _sha256, verify_lock

TABLES = PROJECT_ROOT / "results" / "tables"


def test_final_protocol_requires_a_unchanged_lock(tmp_path):
    lock = tmp_path / "final_protocol.json"
    context = {"settings": [2, 7, 11]}
    with pytest.raises(RuntimeError, match="--freeze"):
        verify_lock(lock, context, freeze=False)
    verify_lock(lock, context, freeze=True)
    original = lock.read_bytes()
    verify_lock(lock, context, freeze=False)
    with pytest.raises(RuntimeError, match="differs"):
        verify_lock(lock, {"settings": [2]}, freeze=True)
    assert lock.read_bytes() == original


def test_final_protocol_matches_step3_and_source_files():
    lock = json.loads((TABLES / "final_protocol.json").read_text())
    assert lock["locked_step3_protocol"] == json.loads(
        (TABLES / "experimental_protocol.json").read_text()
    )
    assert lock["test_evaluation"]["samples"] == 762
    assert lock["test_evaluation"]["methods"] == ["unpruned", *PRIMARY]
    assert lock["test_evaluation"]["optimization_after_test"] is False
    for name, digest in lock["archive_sha256"].items():
        assert _sha256(TABLES / name) == digest
    for name, digest in lock["model_source_sha256"].items():
        assert _sha256(PROJECT_ROOT / "src" / name) == digest


def _key(row):
    return int(row["seed"]), row["method"], row["stage"], float(row["target_reduction"])


@pytest.fixture(scope="module")
def final_rows():
    rows = _read_csv(TABLES / "final_test_results.csv")
    keyed = {_key(row): row for row in rows}
    assert len(keyed) == len(rows) == 39
    assert set(keyed) == set(product(SEEDS, PRIMARY, STAGES, TARGETS)) | {
        (seed, "unpruned", "unpruned", 0.0) for seed in SEEDS
    }
    return keyed


def test_final_metrics_match_predictions_and_archived_model_choices(final_rows):
    archived = {
        _key(row): row for row in _read_csv(TABLES / "experiment_results.csv")
        if row["study"] == "primary"
    }
    groups = defaultdict(list)
    for row in _read_csv(TABLES / "final_test_predictions.csv"):
        groups[_key(row)].append(row)
    assert groups.keys() == final_rows.keys()

    split_ids = {row["dataset_row_id"] for row in next(iter(groups.values()))}
    assert len(split_ids) == 762
    for key, row in final_rows.items():
        samples = groups[key]
        assert len(samples) == int(row["test_samples"]) == 762
        assert {sample["dataset_row_id"] for sample in samples} == split_ids
        for field in ("removed_neuron_ids_by_layer", "hidden_widths", "score_ties_by_layer",
                      "total_parameters", "dense_multiply_adds_per_example"):
            assert row[field] == archived[key][field]
        p = np.array([float(sample["probability_class_1"]) for sample in samples])
        labels = np.array([int(sample["true_label"]) for sample in samples])
        predicted = np.array([int(sample["predicted_label"]) for sample in samples])
        np.testing.assert_array_equal(predicted, p > 0.5)
        correct = np.count_nonzero(predicted == labels)
        baseline_correct = int(final_rows[key[0], "unpruned", "unpruned", 0.0]["test_correct"])
        assert int(row["test_correct"]) == correct
        assert float(row["test_accuracy_percent"]) == 100 * (correct / 762)
        assert float(row["test_change_vs_baseline_pp"]) == 100 * (correct - baseline_correct) / 762
        assert float(row["test_binary_cross_entropy"]) == pytest.approx(
            -np.log(np.where(labels == 1, p, 1 - p)).mean(), abs=1e-14
        )
    for target, stage in product((0.2, 0.4), STAGES):
        apoz = groups[2, "apoz", stage, target]
        contribution = groups[2, "contribution", stage, target]
        assert [r["probability_class_1"] for r in apoz] == [
            r["probability_class_1"] for r in contribution
        ]


def test_final_paired_statistics_and_macs_use_locked_denominators(final_rows):
    summary = _read_csv(TABLES / "final_test_summary.csv")
    assert len(summary) == 24
    for target, stage in product(TARGETS, STAGES):
        group = [r for r in summary if float(r["target_reduction"]) == target and r["stage"] == stage]
        differences = []
        for seed in SEEDS:
            delta = int(final_rows[seed, "contribution", stage, target]["test_correct"]) - int(
                final_rows[seed, "apoz", stage, target]["test_correct"]
            )
            differences.append(100 * delta / 762)
            per_seed, = [r for r in group if r["seed"] == str(seed)]
            assert int(per_seed["paired_correct_difference"]) == delta
        aggregate, = [r for r in group if r["row_type"] == "aggregate"]
        assert int(aggregate["seed_count"]) == 3
        assert float(aggregate["paired_difference_pp"]) == pytest.approx(mean(differences))
        assert float(aggregate["paired_sample_sd_pp"]) == pytest.approx(stdev(differences))

    rows = _read_csv(TABLES / "final_compression.csv")
    assert len(rows) == 4
    for row, count, macs in zip(rows, (5351, 4248, 3213, 2137), (5200, 4114, 3097, 2043)):
        assert int(row["total_parameters"]) == count
        assert float(row["actual_parameter_reduction"]) == (5351 - count) / 5351
        assert int(row["dense_macs_per_example"]) == macs
        assert float(row["theoretical_mac_reduction"]) == (5200 - macs) / 5200
