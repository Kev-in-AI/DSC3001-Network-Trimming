"""Float64 multiclass ReLU MLP with the same parameter layout as the Rice MLP."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Schedule:
    epochs: int
    learning_rate: float
    batch_size: int = 256
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    metric_interval: int = 5


def initialize(widths, seed):
    if len(widths) < 3 or min(widths) < 1 or widths[-1] < 2:
        raise ValueError("Expected positive widths, a hidden layer, and at least two classes.")
    rng = np.random.default_rng(seed)
    params = {}
    for layer, (inputs, outputs) in enumerate(zip(widths, widths[1:]), start=1):
        variance_scale = 1 if layer == len(widths) - 1 else 2
        params[f"W{layer}"] = rng.standard_normal((outputs, inputs)) * np.sqrt(
            variance_scale / inputs
        )
        params[f"b{layer}"] = np.zeros((outputs, 1))
    return params


def forward_logits(features, params, *, retained=None):
    """Use column samples; optional masking is a reference for compaction checks."""
    activation = features
    cache = []
    last = len(params) // 2
    for layer in range(1, last + 1):
        logits = params[f"W{layer}"] @ activation + params[f"b{layer}"]
        cache.append((activation, logits))
        if layer < last:
            activation = np.maximum(0, logits)
            if retained is not None:
                removed = np.ones(activation.shape[0], dtype=bool)
                removed[retained[layer - 1]] = False
                activation[removed, :] = 0
    return logits, cache


def hidden_activations(features, params):
    _, cache = forward_logits(features, params)
    return tuple(activation for activation, _ in cache[1:])


def log_softmax(logits):
    shifted = logits - logits.max(axis=0, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=0, keepdims=True))


def softmax(logits):
    return np.exp(log_softmax(logits))


def cross_entropy(logits, labels):
    return float(-log_softmax(logits)[labels, np.arange(labels.size)].mean())


def backward(probabilities, labels, cache, params):
    gradients = {}
    dz = probabilities.copy()
    dz[labels, np.arange(labels.size)] -= 1
    dz /= labels.size
    for layer in range(len(cache), 0, -1):
        activation, _ = cache[layer - 1]
        gradients[f"W{layer}"] = dz @ activation.T
        gradients[f"b{layer}"] = dz.sum(axis=1, keepdims=True)
        if layer > 1:
            dz = (params[f"W{layer}"].T @ dz) * (cache[layer - 2][1] > 0)
    return gradients


def evaluate(features, labels, params):
    logits, _ = forward_logits(features, params)
    return {
        "accuracy": float(np.mean(np.argmax(logits, axis=0) == labels)),
        "cross_entropy": cross_entropy(logits, labels),
    }


def _validate_inputs(features, labels, params):
    n_classes = params[f"W{len(params) // 2}"].shape[0]
    if (
        features.ndim != 2
        or features.shape != (params["W1"].shape[1], labels.size)
        or labels.ndim != 1
        or labels.size == 0
        or not np.issubdtype(labels.dtype, np.integer)
        or np.any((labels < 0) | (labels >= n_classes))
        or not np.isfinite(features).all()
    ):
        raise ValueError("Invalid features or zero-based multiclass labels.")


def train(fit, validation, checkpoint, schedule, *, batch_seed):
    """Run Adam on fit batches. Validation only records metrics."""
    _validate_inputs(*fit, checkpoint)
    _validate_inputs(*validation, checkpoint)
    if min(schedule.epochs, schedule.batch_size, schedule.metric_interval) < 1:
        raise ValueError("Epochs, batch size, and metric interval must be positive.")
    params = {name: value.copy() for name, value in checkpoint.items()}
    first = {name: np.zeros_like(value) for name, value in params.items()}
    second = {name: np.zeros_like(value) for name, value in params.items()}
    rng = np.random.default_rng(batch_seed)
    features, labels = fit
    history = []
    step = 0
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for epoch in range(1, schedule.epochs + 1):
            order = rng.permutation(labels.size)
            for offset in range(0, order.size, schedule.batch_size):
                batch = order[offset:offset + schedule.batch_size]
                logits, cache = forward_logits(features[:, batch], params)
                gradients = backward(softmax(logits), labels[batch], cache, params)
                step += 1
                bias1 = 1 - schedule.beta1 ** step
                bias2 = 1 - schedule.beta2 ** step
                for name, value in params.items():
                    gradient = gradients[name]
                    first[name] *= schedule.beta1
                    first[name] += (1 - schedule.beta1) * gradient
                    second[name] *= schedule.beta2
                    second[name] += (1 - schedule.beta2) * np.square(gradient)
                    value -= schedule.learning_rate * (first[name] / bias1) / (
                        np.sqrt(second[name] / bias2) + schedule.epsilon
                    )
            if epoch == 1 or epoch % schedule.metric_interval == 0 or epoch == schedule.epochs:
                history.append({"epoch": epoch, **evaluate_splits(fit, validation, params)})
    return params, history


def evaluate_splits(fit, validation, params):
    return {
        f"{partition}_{metric}": value
        for partition, data in (("train", fit), ("validation", validation))
        for metric, value in evaluate(*data, params).items()
    }
