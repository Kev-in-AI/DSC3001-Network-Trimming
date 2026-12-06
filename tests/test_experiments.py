import csv
import json
from statistics import stdev

import numpy as np
import pytest

from src import experiments
from src.model import backward, binary_cross_entropy, fine_tune, forward, initialize
from src.pruning import compact_network


@pytest.fixture
def compact_problem():
    params = initialize((7, 6, 5, 4, 1), seed=7)
    for layer in range(1, 4):
        params[f"b{layer}"] += 0.5
    params = compact_network(params, ([0, 2, 3], [1, 3, 4], [0, 1]))
    features = np.random.default_rng(1).normal(size=(7, 12))
    labels = np.array([[0, 1] * 6])
    return params, features, labels


def test_compact_backward_matches_shapes_and_finite_differences(compact_problem):
    params, features, labels = compact_problem
    probabilities, cache = forward(features, params)
    gradients = backward(probabilities, labels, cache, params)
    eps = 1e-5
    for name, array in params.items():
        assert gradients[name].shape == array.shape
        assert np.isfinite(gradients[name]).all()
        original = array[0, 0]
        array[0, 0] = original + eps
        plus = binary_cross_entropy(forward(features, params)[0], labels)
        array[0, 0] = original - eps
        minus = binary_cross_entropy(forward(features, params)[0], labels)
        array[0, 0] = original
        assert gradients[name][0, 0] == pytest.approx((plus - minus) / (2 * eps), abs=1e-9)


def test_fine_tuning_continues_checkpoint_with_baseline_update(compact_problem):
    params, features, labels = compact_problem
    original = {key: array.copy() for key, array in params.items()}
    predictions, cache = forward(features, params)
    gradients = backward(predictions, labels, cache, params)
    tuned, history = fine_tune(features, labels, params, epochs=1)
    assert history == [binary_cross_entropy(predictions, labels)]
    for name, array in params.items():
        np.testing.assert_array_equal(tuned[name], array - 0.01 * gradients[name])
        np.testing.assert_array_equal(array, original[name])
        assert not np.shares_memory(array, tuned[name])
    final, longer_history = fine_tune(features, labels, params, epochs=20)
    assert len(longer_history) == 20
    assert np.isfinite(longer_history).all()
    assert longer_history[-1] < longer_history[0]
    assert np.isfinite(forward(features, final)[0]).all()


def test_overlap_distinguishes_cutoff_tie_choices_from_strict_disagreements():
    scores = {
        "apoz": np.array([0.9, 0.7, 0.7, 0.6, 0.6]),
        "contribution": np.array([2., 2., 0., 1., 3.]),
    }
    row = experiments.selection_overlap({0, 1}, {2, 3}, scores)
    assert row["apoz_tied_groups"] == 2
    assert row["apoz_neurons_in_ties"] == 4
    assert row["apoz_cutoff_removed_ids"] == [1]
    assert row["apoz_cutoff_retained_ids"] == [2]
    assert row["apoz_cutoff_splits_tie"]
    assert row["apoz_tie_resolvable_replacements"] == 1
    assert row["beyond_apoz_tie_replacements"] == 1
    assert row["jaccard"] == 0
    assert row["symmetric_difference"] == 4


def test_paired_summary_uses_seed_differences_and_sample_sd():
    rows = []
    overlap = []
    for seed, difference in zip(experiments.SEEDS, (0, 1, 3)):
        overlap.append({
            "target_reduction": 0.2, "seed": seed, "identical_across_all_layers": seed == 2,
        })
        for stage in experiments.STAGES:
            for method, correct in (("apoz", 50), ("contribution", 50 + difference)):
                rows.append({
                    "study": "primary", "target_reduction": 0.2, "actual_reduction": 0.206,
                    "stage": stage, "seed": seed, "method": method, "validation_samples": 100,
                    "validation_correct": correct, "validation_accuracy": correct / 100,
                })
    summary = experiments.summarize(rows, overlap)
    for stage in experiments.STAGES:
        pairs = [row for row in summary if row["stage"] == stage and row["row_type"] == "seed"]
        aggregate, = [
            row for row in summary if row["stage"] == stage and row["row_type"] == "aggregate"
        ]
        assert [row["paired_difference_pp"] for row in pairs] == [0, 1, 3]
        assert pairs[0]["identical_selection"]
        assert aggregate["paired_difference_pp"] == pytest.approx(4 / 3)
        assert aggregate["paired_sample_sd_pp"] == pytest.approx(stdev((0, 1, 3)))


def test_seeded_experiment_reruns_and_csvs_are_consistent(monkeypatch, tmp_path):
    rng = np.random.default_rng(14)
    fit = (rng.normal(size=(7, 8)), np.array([[0, 0, 1, 1, 0, 1, 0, 1]]))
    validation = (rng.normal(size=(7, 4)), np.array([[0, 1, 0, 1]]))
    train = experiments.train
    trained_seeds = []

    def record_train(features, labels, *, seed, epochs):
        assert features is fit[0] and labels is fit[1]
        trained_seeds.append(seed)
        return train(features, labels, seed=seed, epochs=epochs)

    monkeypatch.setattr(experiments, "train", record_train)
    settings = {"seeds": (2, 7), "baseline_epochs": 3, "fine_tune_epochs": 2}
    first = experiments.run_experiment(fit, validation, **settings)
    second = experiments.run_experiment(fit, validation, **settings)
    assert trained_seeds == [2, 7, 2, 7]
    assert first == second
    summary = experiments.summarize(first.rows, first.overlap)
    experiments.write_tables(tmp_path, first, summary, {"held_out_evaluated": False})
    assert len(first.rows) == 2 * (1 + 3 * 4 * 2)
    assert len(first.overlap) == 2 * 3 * 4
    assert len(first.curves) == 2 * (3 + 3 * 4 * 2)
    for name, expected in (
        ("experiment_results.csv", first.rows),
        ("experiment_summary.csv", summary),
        ("selection_overlap.csv", first.overlap),
        ("training_curves.csv", first.curves),
    ):
        with (tmp_path / name).open(newline="") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == len(expected)
        assert list(rows[0]) == list(expected[0])
    with (tmp_path / "experiment_results.csv").open(newline="") as file:
        metric_rows = list(csv.DictReader(file))
    candidate = next(row for row in metric_rows if row["method"] == "apoz")
    assert json.loads(candidate["hidden_widths"]) == [22, 44, 45, 22]
    assert list(map(len, json.loads(candidate["removed_neuron_ids_by_layer"]))) == [3, 6, 5, 3]
    assert float(candidate["validation_accuracy"]) == int(candidate["validation_correct"]) / 4
    assert json.loads((tmp_path / "experimental_protocol.json").read_text()) == {
        "held_out_evaluated": False
    }
