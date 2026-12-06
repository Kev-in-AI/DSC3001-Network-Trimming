from statistics import stdev

import numpy as np
import pytest

from experiments.extended.phase_b.analysis import METRICS, selection_overlap, summarize
from experiments.extended.phase_b.scoring import (
    METHODS, compact_for_score, incoming_l2, random_ranks, sample_activation_gradients,
    taylor_scores,
)
from src.extended.model import cross_entropy, forward_logits, initialize
from src.extended.pruning import check_compaction
from src.model import parameter_metrics
from src.pruning import proportional_plans


def test_random_ranks_are_permutations_and_seed_coordinates_are_independent():
    widths = (20, 15, 7)
    args = {"uci_id": 80, "seed": 2, "target_percent": 40, "draw": 3}
    ranks = random_ranks(widths, **args)
    for width, original, repeat in zip(widths, ranks, random_ranks(widths, **args)):
        np.testing.assert_array_equal(np.sort(original), np.arange(width))
        np.testing.assert_array_equal(original, repeat)
    for field in args:
        alternate = random_ranks(widths, **{**args, field: args[field] + 1})
        assert not np.array_equal(ranks[0], alternate[0])


def test_incoming_scores_use_weight_rows_without_bias_or_output_classes():
    params = {
        "W1": np.array([[3., 4.], [0., 0.], [0., -2.]]), "b1": np.full((3, 1), 50.),
        "W2": np.array([[1., 2., 2.], [2., 3., 6.]]), "b2": np.zeros((2, 1)),
        "W3": np.full((4, 2), 99.), "b3": np.zeros((4, 1)),
    }
    first, second = incoming_l2(params)
    np.testing.assert_array_equal(first, [5, 0, 2])
    np.testing.assert_array_equal(second, [3, 7])


def test_taylor_takes_absolute_value_before_sample_average():
    params = {
        "W1": np.array([[1.]]), "b1": np.zeros((1, 1)),
        "W2": np.array([[1.], [-1.]]), "b2": np.array([[-1.], [1.]]),
    }
    labels = np.array([0, 1, 0, 1])
    x = np.ones((1, 4))
    logits, cache = forward_logits(x, params)
    da, = sample_activation_gradients(logits, labels, cache, params)
    np.testing.assert_array_equal(da, [[-1, 1, -1, 1]])
    score, = taylor_scores(x, labels, params, batch_size=3)
    np.testing.assert_array_equal(score, [1])
    assert np.abs((x * da).mean()) == 0


def _suffix_input_loss(params, activation, layer, label):
    last = len(params) // 2
    for index in range(layer + 1, last + 1):
        activation = params[f"W{index}"] @ activation + params[f"b{index}"]
        if index != last:
            activation = np.maximum(0, activation)
    return cross_entropy(activation, np.array([label]))


def test_post_relu_per_sample_gradients_match_finite_difference_in_every_layer():
    params = initialize((3, 5, 4, 3, 5), seed=11)
    x = np.random.default_rng(7).normal(size=(3, 7))
    y = np.array([0, 1, 2, 3, 4, 1, 0])
    logits, cache = forward_logits(x, params)
    analytical = sample_activation_gradients(logits, y, cache, params)
    eps = 1e-5
    for j, ((activation, _), grad) in enumerate(zip(cache[1:], analytical, strict=True), start=1):
        assert grad.shape == activation.shape
        for neuron, sample in np.ndindex(activation.shape):
            column = activation[:, sample:sample + 1].copy()
            column[neuron] += eps
            plus = _suffix_input_loss(params, column, j, y[sample])
            column[neuron] -= 2 * eps
            minus = _suffix_input_loss(params, column, j, y[sample])
            assert grad[neuron, sample] == pytest.approx((plus - minus) / (2 * eps), abs=1e-9)
    chunked = taylor_scores(x, y, params, batch_size=3)
    full = taylor_scores(x, y, params, batch_size=7)
    for scores, same, (activation, _), grad in zip(chunked, full, cache[1:], analytical, strict=True):
        np.testing.assert_allclose(scores, same, atol=1e-14)
        np.testing.assert_allclose(scores, np.mean(np.abs(activation * grad), axis=1), atol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_compaction_uses_shared_actual_counts_preserves_classes_and_matches_mask(method):
    widths = (6, 10, 9, 7, 5)
    params = initialize(widths, seed=11)
    x = np.random.default_rng(1).normal(size=(6, 12))
    plan, = proportional_plans(widths, (0.4,))
    # All methods use the archived original-neuron-ID tie-break.
    scores = tuple(np.ones(width) for width in widths[1:-1])
    model, retained = compact_for_score(params, scores, plan, method)
    for n_remove, kept, width in zip(plan.neurons_removed, retained, widths[1:-1], strict=True):
        np.testing.assert_array_equal(kept, np.arange(n_remove, width))
    assert model["W4"].shape[0] == 5
    np.testing.assert_array_equal(model["b4"], params["b4"])
    actual = parameter_metrics(model)
    assert actual["total_parameters"] == plan.total_parameters
    assert actual["dense_multiply_adds_per_example"] == plan.dense_multiply_adds_per_example
    assert check_compaction(x, params, model, retained) < 1e-12


def test_aggregation_pairs_random_means_by_seed_and_preserves_mask_uncertainty():
    rows = []
    for s, accuracy in enumerate((0.6, 0.7, 0.8)):
        for method in METHODS:
            offsets = [-0.08 + 0.01 * s, -0.04 + 0.01 * s] if method == "random" else [0.0]
            for draw, delta in enumerate(offsets):
                rows.append({
                    "dataset": "toy", "seed": s, "target_parameter_reduction": 0.4,
                    "actual_parameter_reduction": 0.39, "actual_dense_mac_reduction": 0.4,
                    "method": method, "draw": draw, "full_widths": [2, 4, 2],
                    "compact_widths": [2, 2, 2], "parameters": 12, "dense_macs_per_sample": 8,
                    "retained_original_neuron_ids": [[1, 3] if method == "apoz" else [1, 2]],
                    **{metric: accuracy + delta for metric in METRICS},
                })
    summary, random = summarize(rows)
    row, = [r for r in summary if r["method"] == "random" and r["stage"] == "after"]
    assert row["seed_count"] == 3
    assert row["paired_accuracy_vs_apoz_pp_by_seed"] == pytest.approx([-6, -5, -4])
    assert row["paired_accuracy_vs_apoz_pp_seed_sd"] == pytest.approx(1)
    assert len(random) == 3 and all(r["draw_count"] == 2 for r in random)
    assert random[0]["after_validation_accuracy_sd"] == pytest.approx(stdev([0.52, 0.56]))
    overlaps = selection_overlap(rows)
    row = next(r for r in overlaps if r["left_method"] == "apoz" and r["right_method"] == "taylor")
    assert row["jaccard_removed"] == pytest.approx(1 / 3)
