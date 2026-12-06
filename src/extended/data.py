"""Load the official UCI archives and expose only fit and validation arrays."""

import hashlib
import io
import string
from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "experiments" / "extended" / "data"
SPLIT_SEED = 42
UCI = "https://archive.ics.uci.edu"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"


@dataclass(frozen=True)
class Source:
    uci_id: int
    slug: str
    name: str
    citation: str
    doi: str
    archive: str
    sha256: str
    member: str
    documentation: str
    features: int
    classes: str
    samples: int
    raw_max: int

    @property
    def archive_url(self):
        return f"{UCI}/static/public/{self.uci_id}/{self.slug}.zip"


SOURCES = {
    "optdigits": Source(
        80, "optical+recognition+of+handwritten+digits",
        "Optical Recognition of Handwritten Digits", "Alpaydin, E. & Kaynak, C. (1998)",
        "10.24432/C50P49", "optdigits.zip",
        "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
        "optdigits.tra", "optdigits.names", 64, string.digits, 5620, 16,
    ),
    "letter": Source(
        59, "letter+recognition", "Letter Recognition", "Slate, D. (1991)",
        "10.24432/C5ZP40", "letter.zip",
        "3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f",
        "letter-recognition.data", "letter-recognition.names", 16, string.ascii_uppercase, 20000, 15,
    ),
}

# UCI publishes this histogram for its writer-independent test file.
DIGITS_TEST_COUNTS = (178, 182, 177, 183, 181, 182, 181, 179, 174, 180)


@dataclass(frozen=True)
class DevelopmentData:
    fit: tuple[np.ndarray, np.ndarray]
    validation: tuple[np.ndarray, np.ndarray]
    manifest: dict


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _parse_source(raw, source):
    if source.uci_id == 80:
        table = np.loadtxt(io.BytesIO(raw), delimiter=",", dtype=np.int64)
        x, y = table[:, :-1], table[:, -1]
    else:
        table = np.loadtxt(io.BytesIO(raw), delimiter=",", dtype=str)
        label_ids = {label: index for index, label in enumerate(source.classes)}
        try:
            y = np.array([label_ids[label] for label in table[:, 0]], dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"Unexpected Letter Recognition class {error}") from error
        x = table[:, 1:].astype(np.int64)
    if (
        x.shape[1] != source.features
        or np.any((x < 0) | (x > source.raw_max))
        or not np.array_equal(np.unique(y), np.arange(len(source.classes)))
    ):
        raise ValueError(f"Unexpected feature or class domain for {source.name}.")
    return x, y


def split_indices(labels, *, official_test):
    """Stratify development; use a fixed 20% test split only for Letter."""
    indices = np.arange(labels.size)
    if official_test:
        development = indices
        test = None  # Different physical file; its rows never enter development.
    else:
        development, test = train_test_split(
            indices, test_size=0.2, random_state=SPLIT_SEED, stratify=labels,
        )
    fit, validation = train_test_split(
        development, test_size=0.2, random_state=SPLIT_SEED, stratify=labels[development],
    )
    return fit, validation, test


def _counts(y, classes):
    return dict(zip(classes, np.bincount(y, minlength=len(classes)).tolist(), strict=True))


def _split_record(indices, counts, member):
    return {
        "rows": int(indices.size),
        "class_counts": counts,
        "source_member": member,
        "ordered_zero_based_row_indices_sha256_int64_le": _sha(indices.astype("<i8").tobytes()),
    }


def load_development(name, directory=DATA_DIR):
    source = SOURCES[name]
    archive_path = directory / source.archive
    if not archive_path.is_file():
        raise FileNotFoundError(f"Missing {archive_path}. Download it from {source.archive_url}")
    archive_bytes = archive_path.read_bytes()
    if _sha(archive_bytes) != source.sha256:
        raise ValueError(f"Official archive checksum mismatch: {archive_path}")
    official_test = name == "optdigits"
    with ZipFile(io.BytesIO(archive_bytes)) as archive:
        members = [source.member, source.documentation]
        if official_test:
            members.append("optdigits.tes")
        raw = {member: archive.read(member) for member in members}
        file_records = {
            member: {"sha256": _sha(raw[member]), "zip_member_timestamp": archive.getinfo(member).date_time}
            for member in members
        }
    x, y = _parse_source(raw[source.member], source)
    expected_rows = 3823 if official_test else source.samples
    if y.size != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows in {source.member}, found {y.size}.")
    fit, validation, test = split_indices(y, official_test=official_test)

    if official_test:
        test_member = "optdigits.tes"
        n_test = len(raw[test_member].splitlines())
        if n_test != sum(DIGITS_TEST_COUNTS) or y.size + n_test != source.samples:
            raise ValueError("Official Optdigits split counts differ from UCI metadata.")
        test_record = _split_record(
            np.arange(n_test), dict(zip(source.classes, DIGITS_TEST_COUNTS)), test_member,
        )
        test_record["class_count_source"] = "UCI published histogram; test feature values not parsed"
    else:
        test_record = _split_record(test, _counts(y[test], source.classes), source.member)

    scaler = StandardScaler().fit(x[fit])
    manifest = {
        "uci_id": source.uci_id,
        "name": source.name,
        "attribution": f"{source.citation}. {source.name} [Dataset]. UCI Machine Learning Repository.",
        "doi": f"https://doi.org/{source.doi}",
        "catalog_url": f"{UCI}/dataset/{source.uci_id}/{source.slug}",
        "license": "CC BY 4.0",
        "license_url": LICENSE,
        "version": "UCI downloadable archive pinned by SHA-256; no upstream release tag",
        "archive_url": source.archive_url,
        "archive_sha256": source.sha256,
        "members": file_records,
        "features": source.features,
        "class_mapping": {label: index for index, label in enumerate(source.classes)},
        "total_rows": source.samples,
        "split_policy": (
            "Keep official 1797-row writer-independent test file; stratify original train 80/20."
            if official_test else
            "Stratify the whole file 80/20 into development/test; stratify development 80/20 into fit/validation."
        ),
        "seed_for_each_stratification": SPLIT_SEED,
        "original_order": "Unmodified input archive; split indices reference original member row order.",
        "fit": _split_record(fit, _counts(y[fit], source.classes), source.member),
        "validation": _split_record(validation, _counts(y[validation], source.classes), source.member),
        "test": test_record,
        "missing_values": (
            "Zero in parsed official training file; UCI documents none in official test."
            if official_test else "Zero in parsed source file."
        ),
        "preprocessing": {
            "transform": "Fit-only sklearn StandardScaler; float64 feature matrices; no imputation.",
            "fit_only_mean": scaler.mean_.tolist(),
            "fit_only_scale": scaler.scale_.tolist(),
            "zero_variance_features": np.flatnonzero(scaler.var_ == 0).tolist(),
        },
        "test_evaluated": False,
    }
    return DevelopmentData(
        (scaler.transform(x[fit]).T, y[fit]),
        (scaler.transform(x[validation]).T, y[validation]),
        manifest,
    )
