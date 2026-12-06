"""Additional hidden-neuron scores for the locked multiclass comparison."""

import numpy as np

from src.extended.model import forward_logits, softmax
from src.pruning import compact_network, select_retained

RANDOM_ROOT = 3812026
RANDOM_DRAWS = 5
METHODS = ("apoz", "contribution", "random", "incoming_l2", "taylor")


def incoming_l2(params):
    """Within each hidden layer, compute the L2 norm of each weight row."""
    return tuple(
        np.linalg.norm(params[f"W{layer}"], axis=1)
        for layer in range(1, len(params) // 2)
    )


def random_ranks(widths, *, uci_id, seed, target_percent, draw):
    """A uniform random ordering per layer from an independent PCG64 stream."""
    sequence = np.random.SeedSequence([RANDOM_ROOT, uci_id, seed, target_percent, draw])
    rng = np.random.default_rng(sequence)
    return tuple(rng.permutation(width) for width in widths)


def sample_activation_gradients(logits, labels, cache, params):
    """Return dCE_i / da for each post-ReLU hidden activation column i."""
    dz = softmax(logits)
    dz[labels, np.arange(labels.size)] -= 1
    gradients = []
    for layer in range(len(cache), 1, -1):
        da = params[f"W{layer}"].T @ dz
        gradients.append(da)
        # The current derivative is post-ReLU. Apply its gate only upstream.
        if layer > 2:
            dz = da * (cache[layer - 2][1] > 0)
    return tuple(reversed(gradients))


def taylor_scores(features, labels, params, *, batch_size=256):
    """Mean absolute per-sample activation-gradient products over fit rows."""
    if batch_size < 1 or labels.ndim != 1 or not labels.size or features.shape[1] != labels.size:
        raise ValueError("Expected a positive batch size and nonempty aligned labels.")
    totals = [np.zeros(params[f"W{layer}"].shape[0]) for layer in range(1, len(params) // 2)]
    for start in range(0, labels.size, batch_size):
        batch = slice(start, start + batch_size)
        logits, cache = forward_logits(features[:, batch], params)
        gradients = sample_activation_gradients(logits, labels[batch], cache, params)
        for total, (activation, _), gradient in zip(totals, cache[1:], gradients, strict=True):
            total += np.abs(activation * gradient).sum(axis=1)
    return tuple(total / labels.size for total in totals)


def compact_for_score(params, scores, plan, method):
    """Use the archived ranking and dense structural compaction implementations."""
    retained = select_retained(scores, plan.neurons_removed, prune_high=(method == "apoz"))
    return compact_network(params, retained), retained
