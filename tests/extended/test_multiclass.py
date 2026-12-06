import numpy as np
import pytest

from src.extended.data import SOURCES, load_development, split_indices
from src.extended.model import (
    Schedule, backward, cross_entropy, forward_logits, hidden_activations, initialize,
    log_softmax, softmax, train,
)
from src.extended.pruning import check_compaction, prune, score_layers
from src.model import parameter_metrics
from src.pruning import proportional_plans


def test_softmax_and_log_loss_are_stable_on_extreme_logits():
    logits = np.array([[10000., -10000., 5000.], [9999., 0., 5000.], [-9000., 10000., 5000.]])
    log_p = log_softmax(logits)
    probabilities = softmax(logits)
    assert np.isfinite(log_p).all()
    np.testing.assert_allclose(probabilities.sum(axis=0), 1)
    np.testing.assert_allclose(log_p, log_softmax(logits + np.array([[17, -91, 31]])))
    assert cross_entropy(logits, np.array([2, 0, 1])) > 10000


def test_cross_entropy_logit_gradient_matches_central_difference():
    logits = np.array([[2., -5.], [0.3, 1.], [-0.4, 7.]])
    labels = np.array([2, 1])
    expected = softmax(logits)
    expected[labels, np.arange(labels.size)] -= 1
    expected /= labels.size
    for ix in np.ndindex(logits.shape):
        delta = np.zeros_like(logits)
        delta[ix] = 1e-5
        numerical = (cross_entropy(logits + delta, labels) - cross_entropy(logits - delta, labels)) / 2e-5
        assert expected[ix] == pytest.approx(numerical, abs=1e-9)


def test_all_multiclass_parameter_gradients_match_central_difference():
    params = initialize((3, 4, 2, 3), seed=2)
    features = np.random.default_rng(4).normal(size=(3, 8))
    labels = np.array([0, 1, 2, 2, 0, 1, 2, 0])
    logits, cache = forward_logits(features, params)
    gradients = backward(softmax(logits), labels, cache, params)
    for name, weights in params.items():
        assert gradients[name].shape == weights.shape
        assert np.isfinite(gradients[name]).all()
        for ix in np.ndindex(weights.shape):
            original = weights[ix]
            weights[ix] = original + 1e-5
            high = cross_entropy(forward_logits(features, params)[0], labels)
            weights[ix] = original - 1e-5
            low = cross_entropy(forward_logits(features, params)[0], labels)
            weights[ix] = original
            assert gradients[name][ix] == pytest.approx((high - low) / 2e-5, abs=1e-8)


@pytest.mark.parametrize("official", (False, True))
def test_stratification_and_index_order_are_deterministic(official):
    y = np.repeat(np.arange(4), 200)
    a, b, c = split_indices(y, official_test=official)
    repeat = split_indices(y, official_test=official)
    for i, split in enumerate((a, b) if official else (a, b, c)):
        np.testing.assert_array_equal(split, repeat[i])
        np.testing.assert_allclose(np.bincount(y[split]) / split.size, 0.25)
    if official:
        assert c is None
    np.testing.assert_array_equal(
        np.sort(np.concatenate((a, b) if official else (a, b, c))), np.arange(y.size),
    )


@pytest.mark.parametrize("name,counts", [
    ("optdigits", (3058, 765, 1797)), ("letter", (12800, 3200, 4000)),
])
def test_actual_uci_sources_have_expected_shapes_ranges_and_fit_scaling(name, counts):
    source = SOURCES[name]
    data = load_development(name)
    assert tuple(data.manifest[split]["rows"] for split in ("fit", "validation", "test")) == counts
    for (x, y), size in zip((data.fit, data.validation), counts):
        assert x.shape == (source.features, size)
        assert x.dtype == np.float64
        np.testing.assert_array_equal(np.unique(y), np.arange(len(source.classes)))
        assert np.isfinite(x).all()
    np.testing.assert_allclose(data.fit[0].mean(axis=1), 0, atol=1e-12)
    varying = data.fit[0].std(axis=1) > 0
    np.testing.assert_allclose(data.fit[0].std(axis=1)[varying], 1)
    assert not data.manifest["test_evaluated"]
    assert data.manifest["archive_sha256"] == source.sha256


def test_multiclass_calibration_uses_post_relu_and_outgoing_columns():
    params = {
        "W1": np.array([[1., 0.], [-1., 0.]]), "b1": np.zeros((2, 1)),
        "W2": np.array([[3., 0.], [4., 0.], [0., 2.]]), "b2": np.zeros((3, 1)),
    }
    features = np.array([[2., -4., 0., 0.], [0., 0., 0., 0.]])
    activation, = hidden_activations(features, params)
    np.testing.assert_array_equal(activation, [[2, 0, 0, 0], [0, 4, 0, 0]])
    scores = score_layers(features, params)
    np.testing.assert_array_equal(scores["apoz"][0], [0.75, 0.75])
    np.testing.assert_array_equal(scores["contribution"][0], [2.5, 2.0])
    plan, = proportional_plans((2, 2, 3), (0.4,))
    _, apoz = prune(params, scores["apoz"], plan, method="apoz")
    _, contribution = prune(params, scores["contribution"], plan, method="contribution")
    np.testing.assert_array_equal(apoz[0], [1])
    np.testing.assert_array_equal(contribution[0], [0])


@pytest.mark.parametrize("target", (0, 0.2, 0.4, 0.6))
def test_compact_matches_masked_forward_and_preserves_every_output_class(target):
    widths = (5, 7, 6, 4, 10)
    params = initialize(widths, seed=2)
    features = np.random.default_rng(7).normal(size=(5, 16))
    scores = score_layers(features, params)
    plan, = proportional_plans(widths, (target,))
    for method, vector in scores.items():
        model, kept = prune(params, vector, plan, method=method)
        assert len(kept) == len(widths) - 2
        assert model["W4"].shape[0] == widths[-1]
        np.testing.assert_array_equal(model["b4"], params["b4"])
        logits, _ = forward_logits(features, model)
        assert logits.shape == (10, 16)
        assert check_compaction(features, params, model, kept) < 1e-12
        counts = parameter_metrics(model)
        assert counts["total_parameters"] == plan.total_parameters
        assert counts["dense_multiply_adds_per_example"] == plan.dense_multiply_adds_per_example


def test_seeded_minibatch_training_is_reproducible_and_validation_cannot_change_weights():
    y = np.tile(np.arange(3), 13)
    x = np.eye(3)[y].T
    fit, val = (x[:, :-3], y[:-3]), (x[:, -3:], y[-3:])
    checkpoint = initialize((3, 12, 3), seed=7)
    schedule = Schedule(20, 0.01, batch_size=7, metric_interval=5)
    a, history = train(fit, val, checkpoint, schedule, batch_seed=1007)
    b, repeated = train(fit, val, checkpoint, schedule, batch_seed=1007)
    assert history == repeated
    assert history[-1]["validation_accuracy"] == 1
    assert history[-1]["train_cross_entropy"] < history[0]["train_cross_entropy"]
    c, _ = train(fit, (val[0], (val[1] + 1) % 3), checkpoint, schedule, batch_seed=1007)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a[key], c[key])
        assert not np.shares_memory(a[key], checkpoint[key])


def test_training_rejects_out_of_range_labels():
    features = np.ones((2, 2))
    params = initialize((2, 3, 3), seed=2)
    with pytest.raises(ValueError, match="labels"):
        train((features, np.array([0, 3])), (features, np.array([0, 0])), params,
              Schedule(1, 0.01), batch_seed=2)
