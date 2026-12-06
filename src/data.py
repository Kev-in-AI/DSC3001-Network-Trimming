"""Load the professor's embedded Rice data and reproduce the split."""

import ast
import base64
import gzip
import hashlib
import json
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_NOTEBOOK = PROJECT_ROOT / "original" / "pruning_algorithms.ipynb"
LABELS = {"Cammeo": 0, "Osmancik": 1}
TEST_FRACTION = 0.2
TEST_SEED = 42
VALIDATION_FRACTION = 0.2
VALIDATION_SEED = 42


@dataclass(frozen=True)
class RiceDataset:
    features: np.ndarray
    labels: np.ndarray
    feature_names: tuple[str, ...]
    arff_sha256: str
    notebook_sha256: str


def load_rice(notebook_path=ORIGINAL_NOTEBOOK):
    """Read the embedded literal without executing any notebook code."""
    notebook_bytes = Path(notebook_path).read_bytes()
    notebook = json.loads(notebook_bytes)
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or "_RICE_ARFF_GZIP_BASE64 =" not in source:
            continue
        for statement in ast.parse(source).body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "_RICE_ARFF_GZIP_BASE64"
                for target in statement.targets
            ):
                payload = gzip.decompress(base64.b64decode(ast.literal_eval(statement.value)))
                data, _ = arff.loadarff(StringIO(payload.decode("utf-8")))
                names = data.dtype.names
                features = np.column_stack([data[name] for name in names[:-1]]).astype(float)
                labels = np.array([LABELS[value.decode("utf-8")] for value in data[names[-1]]])
                return RiceDataset(
                    features,
                    labels,
                    names[:-1],
                    hashlib.sha256(payload).hexdigest(),
                    hashlib.sha256(notebook_bytes).hexdigest(),
                )
    raise ValueError(f"Embedded Rice ARFF assignment is missing from {notebook_path}")


def teaching_split(labels):
    """Return the original training and held-out test row indices."""
    return train_test_split(
        np.arange(labels.size), test_size=TEST_FRACTION, random_state=TEST_SEED, stratify=labels
    )


def development_split(labels, training_indices):
    """Split the original training rows into fit and validation indices."""
    return train_test_split(
        training_indices,
        test_size=VALIDATION_FRACTION,
        random_state=VALIDATION_SEED,
        stratify=labels[training_indices],
    )


def neural_inputs(dataset, indices, scaler):
    """Transform a partition using a fitted scaler and return column-wise inputs."""
    return scaler.transform(dataset.features[indices]).T, dataset.labels[indices].reshape(1, -1)


def class_counts(labels):
    return {name: int(np.count_nonzero(labels == value)) for name, value in LABELS.items()}
