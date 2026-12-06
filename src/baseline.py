"""Run and summarize the original unpruned Rice teaching experiment."""

import platform
from importlib.metadata import version

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import (
    LABELS,
    TEST_FRACTION,
    TEST_SEED,
    class_counts,
    neural_inputs,
    teaching_split,
)
from .model import (
    EPOCHS,
    INITIALIZATION_SEED,
    LEARNING_RATE,
    WIDTHS,
    binary_cross_entropy,
    forward,
    parameter_metrics,
    train,
)


def run_teaching_baseline(dataset):
    train_indices, test_indices = teaching_split(dataset.labels)
    scaler = StandardScaler().fit(dataset.features[train_indices])
    x_train, y_train = neural_inputs(dataset, train_indices, scaler)
    with threadpool_limits(limits=1, user_api="blas"):
        params, history = train(x_train, y_train)
        x_test, y_test = neural_inputs(dataset, test_indices, scaler)
        probabilities, _ = forward(x_test, params)
        test_loss = binary_cross_entropy(probabilities, y_test)

    correct = int(np.count_nonzero((probabilities > 0.5) == y_test))
    metrics = {
        "protocol": "original_teaching_split",
        "model": {
            "architecture": list(WIDTHS),
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "initialization_seed": INITIALIZATION_SEED,
            "parameter_shapes": {name: list(value.shape) for name, value in params.items()},
        },
        "dataset": {
            "name": "UCI Rice (Cammeo and Osmancik)",
            "original_notebook_sha256": dataset.notebook_sha256,
            "arff_sha256": dataset.arff_sha256,
            "feature_names": list(dataset.feature_names),
            "feature_shape": list(dataset.features.shape),
            "label_shape": list(dataset.labels.shape),
            "label_mapping": LABELS,
            "test_fraction": TEST_FRACTION,
            "split_seed": TEST_SEED,
            "class_counts": {
                "all": class_counts(dataset.labels),
                "train": class_counts(y_train),
                "test": class_counts(y_test),
            },
            "network_shapes": {
                "train_features": list(x_train.shape),
                "train_labels": list(y_train.shape),
                "test_features": list(x_test.shape),
                "test_labels": list(y_test.shape),
            },
            "scaler_fit_samples": int(scaler.n_samples_seen_),
        },
        "test": {
            "accuracy": correct / y_test.size,
            "correct_predictions": correct,
            "samples": y_test.size,
            "binary_cross_entropy": test_loss,
        },
        "complexity": parameter_metrics(params),
        "counting_conventions": {
            "parameters": "One scalar per stored weight or bias.",
            "memory": "Sum of NumPy weight and bias array nbytes. Excludes metadata and temporaries.",
            "dense_multiply_adds": "One multiply-accumulate per weight, excluding separate "
            "bias additions, activations, and preprocessing.",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "blas_threads_requested": 1,
            **{name: version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
        },
    }
    return metrics, history
