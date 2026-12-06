import numpy as np
import pytest

from src.model import WIDTHS, forward, hidden_activations, initialize, parameter_metrics, sigmoid
from src.pruning import (
    apoz_scores,
    compact_network,
    contribution_scores,
    proportional_plans,
    select_retained,
)
from src.pruning_checks import check_compaction


def test_capture_returns_post_relu_values_in_layer_order():
    params = {
        "W1": np.array([[2.0], [-1.0]]),
        "b1": np.array([[1.0], [0.0]]),
        "W2": np.array([[1.0, -1.0]]),
        "b2": np.array([[1.0]]),
        "W3": np.array([[2.0]]),
        "b3": np.array([[-0.5]]),
    }
    features = np.array([[-1.0, 0.0, 2.0]])
    first, second = hidden_activations(features, params)
    np.testing.assert_array_equal(first, [[0, 1, 5], [1, 0, 0]])
    np.testing.assert_array_equal(second, [[0, 2, 6]])
    np.testing.assert_array_equal(forward(features, params)[0], sigmoid(2 * second - 0.5))


def test_apoz_uses_exact_zeros_per_neuron():
    activations = np.array([[0, 2, 4, 0], [1e-50, 0, 0, 0], [1, 2, 3, 4]])
    np.testing.assert_array_equal(apoz_scores(activations), [0.5, 0.75, 0])


def test_contribution_uses_absolute_activation_and_outgoing_columns():
    activations = np.array([[0, -2], [1, 3], [2, 0]], dtype=float)
    weights = np.array([[3, 0, 8], [4, 2, 15]], dtype=float)
    scores = contribution_scores(activations, weights)
    np.testing.assert_array_equal(scores, [5, 4, 17])

    for neuron, score in enumerate(scores):
        change = weights[:, neuron, None] * activations[neuron]
        assert score == np.linalg.norm(change, axis=0).mean()

    with pytest.raises(ValueError, match="outgoing weight column"):
        contribution_scores(activations, weights.T)


def test_zero_activations_and_zero_outgoing_weights():
    activations = np.array([[0.0, 0.0], [1.0, 3.0]])
    next_weights = np.array([[2.0, 0.0]])
    np.testing.assert_array_equal(apoz_scores(activations), [1, 0])
    np.testing.assert_array_equal(contribution_scores(activations, next_weights), [0, 0])
    assert contribution_scores(np.zeros((2, 3)), np.ones((4, 2))).sum() == 0


@pytest.mark.parametrize(
    ("scores", "prune_high"), [([0.5, 1, 0, 1], True), ([0.5, 0, 1, 0], False)]
)
def test_score_ties_prune_the_smaller_original_index(scores, prune_high):
    scores = np.array(scores, dtype=float)
    for _ in range(2):
        first, second = select_retained((scores, np.zeros(3)), (1, 2), prune_high=prune_high)
        np.testing.assert_array_equal(first, [0, 2, 3])
        np.testing.assert_array_equal(second, [2])


@pytest.mark.parametrize(
    ("target", "hidden", "removed", "parameters", "macs"),
    [
        (0.0, (25, 50, 50, 25), (0, 0, 0, 0), 5351, 5200),
        (0.2, (22, 44, 45, 22), (3, 6, 5, 3), 4248, 4114),
        (0.4, (19, 38, 39, 19), (6, 12, 11, 6), 3213, 3097),
        (0.6, (15, 31, 31, 16), (10, 19, 19, 9), 2137, 2043),
    ],
)
def test_proportional_budgets_match_physical_parameter_counts(
    target, hidden, removed, parameters, macs
):
    plan, = proportional_plans(WIDTHS, (target,))
    assert plan.widths == (7, *hidden, 1)
    assert plan.neurons_removed == removed
    assert plan.total_parameters == parameters
    assert plan.dense_multiply_adds_per_example == macs
    retained = tuple(np.arange(width) for width in hidden)
    actual = parameter_metrics(compact_network(initialize(), retained))
    assert actual["total_parameters"] == parameters
    assert actual["dense_multiply_adds_per_example"] == macs
    assert actual["parameter_memory_bytes"] == parameters * 8


def test_plan_caps_removals_and_rejects_out_of_range_targets():
    plan, = proportional_plans((3, 1, 2, 7, 1), (1.0,))
    assert plan.widths == (3, 1, 1, 1, 1)
    assert plan.neurons_removed == (0, 1, 6)
    with pytest.raises(ValueError, match="targets"):
        proportional_plans(WIDTHS, (-0.01,))


@pytest.mark.parametrize("invalid", [np.array([], dtype=int), [0, 0], [3], [-1], [1.5]])
def test_compaction_rejects_invalid_indices(invalid):
    params = initialize((2, 3, 2, 1))
    with pytest.raises(ValueError):
        compact_network(params, (invalid, [0]))
    with pytest.raises(ValueError, match="every hidden layer"):
        compact_network(params, ([1],))


def test_compaction_slices_both_weight_axes_and_preserves_biases():
    params = initialize((2, 3, 4, 1))
    compact = compact_network(params, ([2, 0], [3, 1]))
    np.testing.assert_array_equal(compact["W1"], params["W1"][[0, 2], :])
    np.testing.assert_array_equal(compact["W2"], params["W2"][np.ix_([1, 3], [0, 2])])
    np.testing.assert_array_equal(compact["W3"], params["W3"][:, [1, 3]])
    for layer, indices in enumerate(([0, 2], [1, 3], [0]), start=1):
        np.testing.assert_array_equal(compact[f"b{layer}"], params[f"b{layer}"][indices, :])
        assert not np.shares_memory(compact[f"b{layer}"], params[f"b{layer}"])
    assert parameter_metrics(compact)["total_parameters"] == 15


def test_no_pruning_is_bitwise_identical():
    params = initialize()
    features = np.random.default_rng(1).normal(size=(7, 21))
    retained = tuple(np.arange(width) for width in WIDTHS[1:-1])
    compact = compact_network(params, retained)
    np.testing.assert_array_equal(forward(features, params)[0], forward(features, compact)[0])
    for name in params:
        np.testing.assert_array_equal(params[name], compact[name])
        assert not np.shares_memory(params[name], compact[name])


def test_masked_and_compacted_match_with_successive_hidden_layers():
    # Positive biases keep selected paths active and expose bias/axis errors.
    params = initialize((3, 5, 6, 4, 1))
    for layer in range(1, 4):
        params[f"b{layer}"] += 0.5
    features = np.random.default_rng(2).normal(size=(3, 23))
    retained = (np.array([1, 4]), np.array([0, 3, 5]), np.array([2]))
    compact = compact_network(params, retained)
    result = check_compaction(features, params, retained, compact)
    assert result["samples"] == 23
    assert np.isfinite(forward(features, compact)[0]).all()
    assert result["max_absolute_error"] < 1e-14

    compact["b4"][0, 0] += 0.1
    with pytest.raises(AssertionError):
        check_compaction(features, params, retained, compact)
