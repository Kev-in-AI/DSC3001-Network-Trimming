import json

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data import PROJECT_ROOT, class_counts, development_split, load_rice, neural_inputs, teaching_split
from src.model import (
    WIDTHS,
    backward,
    forward,
    initialize,
    parameter_metrics,
    train,
)


@pytest.fixture(scope="module")
def rice():
    return load_rice()


def test_rice_shapes_and_labels(rice):
    assert rice.features.shape == (3810, 7)
    assert rice.labels.shape == (3810,)
    assert len(rice.feature_names) == 7
    assert np.isfinite(rice.features).all()
    np.testing.assert_array_equal(np.unique(rice.labels), [0, 1])
    assert class_counts(rice.labels) == {"Cammeo": 1630, "Osmancik": 2180}


def test_splits_preserve_the_holdout_and_class_balance(rice):
    training, test = teaching_split(rice.labels)
    fit, validation = development_split(rice.labels, training)

    np.testing.assert_array_equal(np.sort(np.concatenate((fit, validation))), np.sort(training))
    np.testing.assert_array_equal(
        np.sort(np.concatenate((training, test))), np.arange(rice.labels.size)
    )
    assert test.size == 762
    for indices, expected in (
        (training, {"Cammeo": 1304, "Osmancik": 1744}),
        (fit, {"Cammeo": 1043, "Osmancik": 1395}),
        (validation, {"Cammeo": 261, "Osmancik": 349}),
    ):
        assert class_counts(rice.labels[indices]) == expected

    training_again, test_again = teaching_split(rice.labels)
    fit_again, validation_again = development_split(rice.labels, training_again)
    for indices, rerun in zip(
        (training, test, fit, validation), (training_again, test_again, fit_again, validation_again)
    ):
        np.testing.assert_array_equal(indices, rerun)


def test_standardization_and_network_input_shapes(rice):
    training, _ = teaching_split(rice.labels)
    fit, validation = development_split(rice.labels, training)
    raw_fit = rice.features[fit]
    scaler = StandardScaler().fit(raw_fit)
    x_fit, y_fit = neural_inputs(rice, fit, scaler)
    x_validation, y_validation = neural_inputs(rice, validation, scaler)
    fit_mean, fit_std = raw_fit.mean(axis=0), raw_fit.std(axis=0)

    assert x_fit.shape == (7, fit.size)
    assert y_fit.shape == (1, fit.size)
    assert x_validation.shape == (7, validation.size)
    assert y_validation.shape == (1, validation.size)
    assert scaler.n_samples_seen_ == fit.size
    np.testing.assert_array_equal(y_validation[0], rice.labels[validation])
    np.testing.assert_allclose(x_fit.mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(x_fit.std(axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(x_validation.T, (rice.features[validation] - fit_mean) / fit_std)


def test_parameter_activation_and_gradient_shapes(rice):
    training, _ = teaching_split(rice.labels)
    scaler = StandardScaler().fit(rice.features[training])
    x, y = neural_inputs(rice, training[:12], scaler)
    params = initialize()
    probabilities, cache = forward(x, params)
    gradients = backward(probabilities, y, cache, params)

    assert probabilities.shape == y.shape == (1, 12)
    for layer, (inputs, units) in enumerate(zip(WIDTHS, WIDTHS[1:]), start=1):
        assert params[f"W{layer}"].shape == gradients[f"W{layer}"].shape == (units, inputs)
        assert params[f"b{layer}"].shape == gradients[f"b{layer}"].shape == (units, 1)
        assert cache[layer - 1][0].shape == (inputs, 12)
        assert cache[layer - 1][1].shape == (units, 12)

    assert parameter_metrics(params) == {
        "total_parameters": 5351,
        "weights": 5200,
        "biases": 151,
        "parameter_memory_bytes": 42808,
        "parameter_dtype": "float64",
        "dense_multiply_adds_per_example": 5200,
    }


def test_full_seeded_reruns_are_deterministic_and_finite(rice):
    training, _ = teaching_split(rice.labels)
    fit, validation = development_split(rice.labels, training)
    scaler = StandardScaler().fit(rice.features[fit])
    x_train, y_train = neural_inputs(rice, fit, scaler)
    x_validation, y_validation = neural_inputs(rice, validation, scaler)
    with threadpool_limits(limits=1, user_api="blas"):
        params, history = train(x_train, y_train, seed=2)
        rerun_params, rerun_history = train(x_train, y_train, seed=2)
        probabilities, _ = forward(x_validation, params)
        rerun_probabilities, _ = forward(x_validation, rerun_params)

    assert len(history) == 1000
    assert np.isfinite(history).all()
    assert np.isfinite(probabilities).all()
    assert np.all((0 < probabilities) & (probabilities < 1))
    assert np.count_nonzero((probabilities > 0.5) == y_validation) == 571
    np.testing.assert_array_equal(history, rerun_history)
    np.testing.assert_array_equal(probabilities, rerun_probabilities)
    for name in params:
        np.testing.assert_array_equal(params[name], rerun_params[name])


def test_archived_teaching_baseline_without_scoring_held_out_rows(rice):
    archive = PROJECT_ROOT / "results" / "tables" / "baseline_metrics.json"
    metrics = json.loads(archive.read_text())
    assert metrics["dataset"]["original_notebook_sha256"] == rice.notebook_sha256
    assert metrics["test"]["correct_predictions"] == 691
    assert metrics["test"]["samples"] == 762
