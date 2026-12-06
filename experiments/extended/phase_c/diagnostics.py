"""Fit-side neuron ablations and matched compact-training diagnostics."""

from dataclasses import replace
from math import floor
from statistics import mean, stdev

import numpy as np
from scipy.stats import rankdata

from experiments.extended.phase_b.scoring import incoming_l2, taylor_scores
from experiments.extended.pilot import _timed_train
from src.extended.model import cross_entropy, evaluate_splits, forward_logits, initialize
from src.extended.pruning import score_layers
from src.model import parameter_metrics
from src.pruning import compact_network

IMPORTANCE = ("apoz_importance", "contribution", "incoming_l2", "taylor")


def single_neuron_logits(features, params, layer, neuron):
    """Ablate exactly one post-ReLU output from a full-size checkpoint."""
    widths = [params[f"W{i}"].shape[0] for i in range(1, len(params) // 2)]
    if not 1 <= layer <= len(widths) or not 0 <= neuron < widths[layer - 1]:
        raise ValueError("Ablation requires a valid hidden-layer neuron.")
    retained = [
        np.delete(np.arange(width), neuron) if i == layer else np.arange(width)
        for i, width in enumerate(widths, start=1)
    ]
    return forward_logits(features, params, retained=retained)[0]


def neuron_damage(fit, params):
    x, y = fit
    logits, _ = forward_logits(x, params)
    baseline_ce = cross_entropy(logits, y)
    baseline_acc = float(np.mean(logits.argmax(axis=0) == y))
    scores = score_layers(x, params)
    vectors = {
        "apoz_importance": [1 - v for v in scores["apoz"]],
        "contribution": scores["contribution"],
        "incoming_l2": incoming_l2(params),
        "taylor": taylor_scores(x, y, params, batch_size=256),
    }
    for layer, contribution in enumerate(vectors["contribution"], start=1):
        for neuron in range(contribution.size):
            ablated = single_neuron_logits(x, params, layer, neuron)
            ce = cross_entropy(ablated, y)
            acc = float(np.mean(ablated.argmax(axis=0) == y))
            yield {
                "layer": layer, "neuron": neuron, "calibration_samples": y.size,
                "baseline_fit_ce": baseline_ce, "ablated_fit_ce": ce, "signed_ce_damage": ce - baseline_ce,
                "baseline_fit_accuracy": baseline_acc, "ablated_fit_accuracy": acc,
                "accuracy_change_pp": 100 * (acc - baseline_acc),
                **{method: float(v[layer - 1][neuron]) for method, v in vectors.items()},
            }


def spearman(x, y):
    """Average ranks for ties and a missing result for a constant vector."""
    a, b = rankdata(x, method="average"), rankdata(y, method="average")
    a -= a.mean()
    b -= b.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / scale, -1, 1)) if scale else None


def correlations(rows):
    scopes = sorted({(r["dataset"], r["seed"], r["layer"]) for r in rows})
    per_seed = []
    for dataset, seed, layer in scopes:
        group = [r for r in rows if (r["dataset"], r["seed"], r["layer"]) == (dataset, seed, layer)]
        damage = [r["signed_ce_damage"] for r in group]
        for method in IMPORTANCE:
            x = [r[method] for r in group]
            rho = spearman(x, damage)
            per_seed.append({
                "dataset": dataset, "layer": layer, "method": method, "scope": "seed", "seed": seed,
                "neurons": len(group), "distinct_scores": len(set(x)), "distinct_damage": len(set(damage)),
                "negative_damage_count": sum(d < 0 for d in damage),
                "zero_damage_count": sum(d == 0 for d in damage),
                "spearman_rho": rho, "defined_seed_count": int(rho is not None), "seed_sample_sd": None,
            })
    summary = []
    for dataset, layer, method in sorted({(r["dataset"], r["layer"], r["method"]) for r in per_seed}):
        group = [r for r in per_seed if (r["dataset"], r["layer"], r["method"]) == (dataset, layer, method)]
        values = [r["spearman_rho"] for r in group if r["spearman_rho"] is not None]
        summary.append({
            **group[0], "scope": "seed_mean", "seed": "", "distinct_scores": "", "distinct_damage": "",
            "negative_damage_count": sum(r["negative_damage_count"] for r in group),
            "zero_damage_count": sum(r["zero_damage_count"] for r in group),
            "spearman_rho": mean(values) if values else None, "defined_seed_count": len(values),
            "seed_sample_sd": stdev(values) if len(values) > 1 else None,
        })
    return per_seed + summary


def verify_point(point, row, stage):
    discrepancies = [
        key for key, value in point.items()
        if key != "epoch" and value != float(row[f"{stage}_{key}"])
    ]
    if discrepancies:
        raise ValueError(f"Phase B {stage} mismatch: {discrepancies}.")


def recovery(data, params, row, schedule, *, continuation_epochs=200):
    """Replay the archived endpoint in a single uninterrupted training stream."""
    import json

    if continuation_epochs < schedule.epochs:
        raise ValueError("Continuation must include the archived endpoint.")
    retained = tuple(np.asarray(ids) for ids in json.loads(row["retained_original_neuron_ids"]))
    compact = compact_network(params, retained)
    measured = parameter_metrics(compact)
    if any(
        measured[key] != int(row[field])
        for key, field in (("total_parameters", "parameters"),
                           ("dense_multiply_adds_per_example", "dense_macs_per_sample"))
    ):
        raise ValueError("Rebuilt compact dimensions differ from Phase B.")
    initial = evaluate_splits(data.fit, data.validation, compact)
    verify_point(initial, row, "before")
    _, history, seconds = _timed_train(
        data, compact, replace(schedule, epochs=continuation_epochs), 2000 + int(row["seed"]),
    )
    by_epoch = {r["epoch"]: r for r in history}
    verify_point(by_epoch[schedule.epochs], row, "after")
    return [{"epoch": 0, **initial}, *history], seconds


def training_macs_per_example(widths):
    """Count affine forward, weight gradients and hidden error propagation."""
    weights = [a * b for a, b in zip(widths, widths[1:])]
    return 3 * sum(weights) - weights[0]


def scratch_schedules(full_widths, compact_widths, baseline, fine_tune):
    target = (baseline.epochs * training_macs_per_example(full_widths)
              + fine_tune.epochs * training_macs_per_example(compact_widths))
    equal_macs = floor(target / training_macs_per_example(compact_widths) + 0.5)
    return {"same_baseline_epochs": baseline, "matched_training_macs": replace(baseline, epochs=equal_macs)}


def train_scratch(data, widths, schedule, seed):
    params, curve, seconds = _timed_train(data, initialize(widths, seed), schedule, 1000 + seed)
    return parameter_metrics(params), curve[-1], seconds
