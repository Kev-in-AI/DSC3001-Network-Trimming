"""NumPy MLP adapted from original/pruning_algorithms.ipynb."""

import numpy as np

WIDTHS = (7, 25, 50, 50, 25, 1)
EPOCHS = 1000
LEARNING_RATE = 0.01
INITIALIZATION_SEED = 2


def initialize(widths=WIDTHS, seed=INITIALIZATION_SEED):
    # Local RandomState preserves the notebook's legacy randn sequence.
    rng = np.random.RandomState(seed)
    params = {}
    for layer, (inputs, units) in enumerate(zip(widths, widths[1:]), start=1):
        params[f"W{layer}"] = rng.randn(units, inputs) * 0.1
        params[f"b{layer}"] = rng.randn(units, 1) * 0.1
    return params


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def forward(features, params):
    """Run a full or compact MLP and cache each layer input and pre-activation."""
    return _forward(features, params)


def _forward(features, params, hidden_transform=None):
    activation = features
    cache = []
    last_layer = len(params) // 2
    for layer in range(1, last_layer + 1):
        z = np.dot(params[f"W{layer}"], activation) + params[f"b{layer}"]
        cache.append((activation, z))
        if layer == last_layer:
            activation = sigmoid(z)
        else:
            activation = np.maximum(0, z)
            if hidden_transform is not None:
                activation = hidden_transform(layer, activation)
    return activation, cache


def hidden_activations(features, params):
    """Return post-ReLU arrays in layer order, with one calibration sample per column."""
    _, cache = forward(features, params)
    return tuple(layer_input for layer_input, _ in cache[1:])


def binary_cross_entropy(probabilities, labels):
    n = probabilities.shape[1]
    return float(np.squeeze(-1 / n * (
        np.dot(labels, np.log(probabilities).T)
        + np.dot(1 - labels, np.log(1 - probabilities).T)
    )))


def binary_metrics(probabilities, labels):
    correct = int(np.count_nonzero((probabilities > 0.5) == labels))
    return {
        "accuracy": correct / labels.size,
        "correct_predictions": correct,
        "samples": labels.size,
        "binary_cross_entropy": binary_cross_entropy(probabilities, labels),
    }


def backward(probabilities, labels, cache, params):
    gradients = {}
    n = labels.shape[1]
    d_activation = -(np.divide(labels, probabilities) - np.divide(1 - labels, 1 - probabilities))
    for layer in range(len(cache), 0, -1):
        previous_activation, z = cache[layer - 1]
        if layer == len(cache):
            output = sigmoid(z)
            dz = d_activation * output * (1 - output)
        else:
            dz = d_activation.copy()
            dz[z <= 0] = 0
        gradients[f"W{layer}"] = np.dot(dz, previous_activation.T) / n
        gradients[f"b{layer}"] = np.sum(dz, axis=1, keepdims=True) / n
        d_activation = np.dot(params[f"W{layer}"].T, dz)
    return gradients


def train(features, labels, *, widths=WIDTHS, epochs=EPOCHS, learning_rate=LEARNING_RATE,
          seed=INITIALIZATION_SEED):
    """Perform one full-batch gradient update per epoch."""
    params = initialize(widths, seed)
    return _train_epochs(features, labels, params, epochs, learning_rate)


def fine_tune(features, labels, checkpoint, *, epochs, learning_rate=LEARNING_RATE):
    """Continue full-batch training from an independent copy of a compact checkpoint."""
    params = {name: value.copy() for name, value in checkpoint.items()}
    return _train_epochs(features, labels, params, epochs, learning_rate)


def _train_epochs(features, labels, params, epochs, learning_rate):
    history = []
    for _ in range(epochs):
        probabilities, cache = forward(features, params)
        history.append(binary_cross_entropy(probabilities, labels))
        gradients = backward(probabilities, labels, cache, params)
        for name, value in params.items():
            value -= learning_rate * gradients[name]
    return params, history


def parameter_metrics(params):
    weights = sum(value.size for name, value in params.items() if name.startswith("W"))
    biases = sum(value.size for name, value in params.items() if name.startswith("b"))
    return {
        "total_parameters": weights + biases,
        "weights": weights,
        "biases": biases,
        "parameter_memory_bytes": sum(value.nbytes for value in params.values()),
        "parameter_dtype": str(params["W1"].dtype),
        "dense_multiply_adds_per_example": weights,
    }
