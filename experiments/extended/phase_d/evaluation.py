"""Held-out integrity checks, scoring, and seed-paired aggregation."""

import hashlib
from collections import defaultdict
from statistics import mean, stdev
from zipfile import ZipFile

import numpy as np
from sklearn.preprocessing import StandardScaler

from experiments.extended.pilot import SEEDS
from src.extended.data import DATA_DIR, SOURCES, _counts, _parse_source, _split_record, split_indices
from src.extended.model import cross_entropy, forward_logits


def load_verified_holdout(dataset, manifest):
    """Open test rows only after the driver verifies its immutable lock."""
    source = SOURCES[dataset]
    archive_path = DATA_DIR / source.archive
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != manifest["archive_sha256"]:
        raise ValueError("UCI archive bytes differ from the locked manifest.")
    official = dataset == "optdigits"
    test_member = "optdigits.tes" if official else source.member
    with ZipFile(archive_path) as archive:
        x, y = _parse_source(archive.read(source.member), source)
        if official:
            test_x, test_y = _parse_source(archive.read(test_member), source)
    fit, validation, test = split_indices(y, official_test=official)
    if np.intersect1d(fit, validation).size:
        raise ValueError("Fit and validation row IDs overlap.")
    if official:
        if test_member == source.member or fit.size + validation.size != y.size:
            raise ValueError("Official train/test source boundary failed.")
        test = np.arange(test_y.size)
    else:
        union = np.concatenate([fit, validation, test])
        if np.unique(union).size != y.size or union.size != y.size:
            raise ValueError("Letter partitions overlap or do not cover the original source.")
        test_x, test_y = x[test], y[test]

    for name, indices, labels, member in (
        ("fit", fit, y[fit], source.member), ("validation", validation, y[validation], source.member),
        ("test", test, test_y, test_member),
    ):
        record = _split_record(indices, _counts(labels, source.classes), member)
        if any(manifest[name][key] != value for key, value in record.items()):
            raise ValueError(f"Locked partition differs for {dataset}/{name}.")
    scaler = StandardScaler().fit(x[fit])
    reference = manifest["preprocessing"]
    np.testing.assert_array_equal(scaler.mean_, reference["fit_only_mean"])
    np.testing.assert_array_equal(scaler.scale_, reference["fit_only_scale"])
    # Coarse integer feature vectors may collide; physical row IDs stay disjoint.
    fit_vectors = {tuple(row) for row in x[fit]}
    matching_vectors = sum(tuple(row) in fit_vectors for row in test_x)
    integrity = {
        "archive_sha256": manifest["archive_sha256"],
        "test_member": test_member,
        "predefined_stratification_seed": manifest["seed_for_each_stratification"],
        "fit_validation_test_counts": [fit.size, validation.size, test.size],
        "manifest_indices_and_class_counts_verified": True,
        "partition_row_id_overlap": 0,
        "test_rows_with_equal_raw_feature_vector_in_fit": matching_vectors,
        "official_writer_independent_test": official,
        "fit_only_scaler_exactly_reproduced": True,
        "test_used_for_training_or_selection": False,
    }
    return (scaler.transform(test_x).T, test_y), integrity


def test_metrics(features, labels, params):
    logits, _ = forward_logits(features, params)
    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite held-out logits.")
    count = int(np.count_nonzero(logits.argmax(axis=0) == labels))
    return {"test_correct": count, "test_samples": labels.size,
            "test_accuracy": count / labels.size, "test_accuracy_percent": 100 * count / labels.size,
            "test_cross_entropy": cross_entropy(logits, labels)}


def score(checkpoints, arrays, heldout):
    rows = []
    dense, apoz = {}, {}
    for entry in checkpoints:
        ds, seed, target, stage = (entry[k] for k in ("dataset", "seed", "target_parameter_reduction", "stage"))
        metrics = test_metrics(*heldout[ds], arrays[entry["configuration_id"]])
        row = {**entry, **metrics}
        rows.append(row)
        if stage == "dense":
            dense[ds, seed] = row["test_correct"]
        if entry["method"] == "apoz":
            apoz[ds, seed, target, stage] = row["test_correct"]
    for row in rows:
        ds, seed, target, stage = (
            row[k] for k in ("dataset", "seed", "target_parameter_reduction", "stage")
        )
        ref = apoz.get((ds, seed, target, "after" if stage == "scratch" else stage))
        n = row["test_samples"]
        row.update(
            test_accuracy_change_vs_dense_pp=100 * (row["test_correct"] - dense[ds, seed]) / n,
            test_accuracy_difference_vs_apoz_pp=100 * (row["test_correct"] - ref) / n if ref is not None else None,
        )
    return rows


def aggregate(rows):
    """Collapse random masks within a seed before estimating across-seed variability."""
    groups = defaultdict(list)
    keys = ("dataset", "target_parameter_reduction", "stage", "method", "policy")
    for row in rows:
        groups[tuple(row[k] for k in keys) + (row["seed"],)].append(row)
    seeds = []
    for key, group in groups.items():
        row = group[0]
        expected = {str(draw) for draw in range(5)} if row["method"] == "random" else {""}
        if len(group) != len(expected) or {r["draw"] for r in group} != expected:
            raise ValueError("Expected one deterministic model or five distinct random masks per seed.")
        accuracy_pp = [100 * r["test_accuracy"] for r in group]
        seeds.append({
            **dict(zip(keys, key[:-1], strict=True)), "scope": "seed", "seed": key[-1], "seed_count": 1,
            "masks_per_seed": len(group), "actual_parameter_reduction": row["actual_parameter_reduction"],
            "parameters": row["parameters"], "dense_macs_per_sample": row["dense_macs_per_sample"],
            "test_samples": row["test_samples"], "test_correct_mean": mean(r["test_correct"] for r in group),
            "test_accuracy": mean(r["test_accuracy"] for r in group), "test_accuracy_seed_sd": None,
            "test_cross_entropy": mean(r["test_cross_entropy"] for r in group), "test_ce_seed_sd": None,
            "validation_accuracy": mean(r["validation_accuracy"] for r in group),
            "validation_cross_entropy": mean(r["validation_cross_entropy"] for r in group),
            "validation_accuracy_seed_sd": None,
            "test_minus_validation_accuracy_pp": 100 * mean(r["test_accuracy"] - r["validation_accuracy"] for r in group),
            "test_accuracy_change_vs_dense_pp": mean(r["test_accuracy_change_vs_dense_pp"] for r in group),
            "test_accuracy_change_vs_dense_seed_sd_pp": None,
            "test_accuracy_difference_vs_apoz_pp": mean(r["test_accuracy_difference_vs_apoz_pp"] for r in group)
            if row["test_accuracy_difference_vs_apoz_pp"] is not None else None,
            "test_accuracy_difference_vs_apoz_seed_sd_pp": None,
            "within_seed_mask_accuracy_sd_pp": stdev(accuracy_pp) if len(group) > 1 else None,
            "within_seed_mask_accuracy_min_pp": min(accuracy_pp) if len(group) > 1 else None,
            "within_seed_mask_accuracy_max_pp": max(accuracy_pp) if len(group) > 1 else None,
        })
    by_case = defaultdict(list)
    for row in seeds:
        by_case[tuple(row[k] for k in keys)].append(row)
    averages = []
    for group in by_case.values():
        if tuple(sorted(r["seed"] for r in group)) != SEEDS:
            raise ValueError("All locked seeds must be represented.")
        def values(key):
            return [r[key] for r in group if r[key] is not None]
        averages.append({
            **group[0], "scope": "seed_mean", "seed": "", "seed_count": len(group),
            **{key: mean(values(key)) if values(key) else None
               for key in ("test_correct_mean", "test_accuracy", "test_cross_entropy", "validation_accuracy",
                           "validation_cross_entropy", "test_minus_validation_accuracy_pp",
                           "test_accuracy_change_vs_dense_pp", "test_accuracy_difference_vs_apoz_pp")},
            "test_accuracy_seed_sd": stdev(values("test_accuracy")),
            "test_ce_seed_sd": stdev(values("test_cross_entropy")),
            "validation_accuracy_seed_sd": stdev(values("validation_accuracy")),
            "test_accuracy_change_vs_dense_seed_sd_pp": stdev(values("test_accuracy_change_vs_dense_pp")),
            "test_accuracy_difference_vs_apoz_seed_sd_pp": stdev(values("test_accuracy_difference_vs_apoz_pp"))
            if values("test_accuracy_difference_vs_apoz_pp") else None,
            "within_seed_mask_accuracy_sd_pp": None, "within_seed_mask_accuracy_min_pp": None,
            "within_seed_mask_accuracy_max_pp": None,
        })
    return seeds + averages


def paired_differences(rows):
    lookup = {
        (r["dataset"], r["target_parameter_reduction"], r["stage"], r["seed"], r["method"]): r
        for r in rows if r["scope"] == "seed" and r["method"] in ("apoz", "contribution")
    }
    output = []
    for ds, target, stage in sorted({key[:3] for key in lookup}):
        group = []
        for seed in SEEDS:
            apoz = lookup[ds, target, stage, seed, "apoz"]
            contrib = lookup[ds, target, stage, seed, "contribution"]
            correct = int(contrib["test_correct_mean"] - apoz["test_correct_mean"])
            group.append({
                "dataset": ds, "target_parameter_reduction": target,
                "actual_parameter_reduction": apoz["actual_parameter_reduction"], "stage": stage,
                "scope": "seed", "seed": seed, "seed_count": 1,
                "test_samples": apoz["test_samples"], "test_correct_difference": correct,
                "test_contribution_minus_apoz_pp": 100 * correct / apoz["test_samples"],
                "test_seed_sd_pp": None,
                "validation_contribution_minus_apoz_pp": 100 * (
                    contrib["validation_accuracy"] - apoz["validation_accuracy"]
                ),
                "validation_seed_sd_pp": None,
            })
        output.extend(group)
        test = [r["test_correct_difference"] for r in group]
        val = [r["validation_contribution_minus_apoz_pp"] for r in group]
        output.append({
            **group[0], "scope": "seed_mean", "seed": "", "seed_count": 3,
            "test_correct_difference": mean(test),
            "test_contribution_minus_apoz_pp": 100 * mean(test) / group[0]["test_samples"],
            "test_seed_sd_pp": 100 * stdev(test) / group[0]["test_samples"],
            "validation_contribution_minus_apoz_pp": mean(val), "validation_seed_sd_pp": stdev(val),
        })
    return output
