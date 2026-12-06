"""Reference checks for structured compaction, for verification only."""

import numpy as np

from .model import _forward, forward


def _masked_probabilities(features, params, retained):
    """Keep the full arrays and zero excluded activations after each ReLU."""
    def zero_removed(layer, activation):
        removed = np.ones(activation.shape[0], dtype=bool)
        removed[retained[layer - 1]] = False
        masked = activation.copy()
        masked[removed, :] = 0
        return masked

    probabilities, _ = _forward(features, params, hidden_transform=zero_removed)
    return probabilities


def check_compaction(features, params, retained, compact, *, rtol=1e-12, atol=1e-14):
    """Assert masked/compact agreement and report observed probability errors."""
    reference = _masked_probabilities(features, params, retained)
    probabilities, _ = forward(features, compact)
    if not (np.isfinite(reference).all() and np.isfinite(probabilities).all()):
        raise AssertionError("Expected finite probabilities from both networks.")
    np.testing.assert_allclose(probabilities, reference, rtol=rtol, atol=atol, equal_nan=False)
    error = np.abs(probabilities - reference)
    return {
        "samples": probabilities.shape[1],
        "max_absolute_error": float(error.max()),
        "mean_absolute_error": float(error.mean()),
        "rtol": rtol,
        "atol": atol,
    }
