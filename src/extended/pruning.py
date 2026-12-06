"""Apply the Rice ranking and physical compaction to multiclass ReLU layers."""

import numpy as np

from src.pruning import apoz_scores, compact_network, contribution_scores, select_retained

from .model import forward_logits, hidden_activations, softmax


def score_layers(fit_features, params):
    activations = hidden_activations(fit_features, params)
    return {
        "apoz": tuple(apoz_scores(layer) for layer in activations),
        "contribution": tuple(
            contribution_scores(layer, params[f"W{index + 1}"])
            for index, layer in enumerate(activations, start=1)
        ),
    }


def prune(params, layer_scores, plan, *, method):
    if method not in ("apoz", "contribution"):
        raise ValueError(f"Unknown pruning method: {method}")
    retained = select_retained(layer_scores, plan.neurons_removed, prune_high=method == "apoz")
    return compact_network(params, retained), retained


def check_compaction(features, original, compact, retained):
    """Compare original logits with masked activations and compact logits/probabilities."""
    masked, _ = forward_logits(features, original, retained=retained)
    reduced, _ = forward_logits(features, compact)
    np.testing.assert_allclose(reduced, masked, rtol=1e-12, atol=1e-12, equal_nan=False)
    np.testing.assert_allclose(softmax(reduced), softmax(masked), rtol=1e-12, atol=1e-14, equal_nan=False)
    return float(np.max(np.abs(reduced - masked)))
