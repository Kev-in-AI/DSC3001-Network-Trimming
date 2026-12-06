"""Hidden-neuron scoring, shared proportional budgets, and dense compaction."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np


def apoz_scores(activations):
    """Fraction of exact post-ReLU zeros per neuron. Prune higher scores first."""
    if activations.ndim != 2 or activations.shape[1] == 0:
        raise ValueError("Expected a neuron-by-sample matrix with calibration samples.")
    return np.mean(activations == 0, axis=1)


def contribution_scores(activations, next_weights):
    """Mean magnitude of the local change to next-layer preactivations."""
    if activations.ndim != 2 or activations.shape[1] == 0:
        raise ValueError("Expected a neuron-by-sample matrix with calibration samples.")
    if next_weights.ndim != 2 or next_weights.shape[1] != activations.shape[0]:
        raise ValueError("Expected one outgoing weight column per hidden neuron.")
    return np.mean(np.abs(activations), axis=1) * np.linalg.norm(next_weights, axis=0)


def select_retained(layer_scores, neurons_removed, *, prune_high):
    """Select within each layer, breaking score ties by smaller original index."""
    if len(layer_scores) != len(neurons_removed):
        raise ValueError("Expected one removal count per scored layer.")
    retained = []
    for scores, count in zip(layer_scores, neurons_removed):
        if scores.ndim != 1 or not np.isfinite(scores).all():
            raise ValueError("Expected a vector of finite scores for each layer.")
        if not isinstance(count, (int, np.integer)) or not 0 <= count < scores.size:
            raise ValueError("Removal counts must leave at least one neuron per layer.")
        order = np.argsort(-scores if prune_high else scores, kind="stable")
        retained.append(np.sort(order[count:]))
    return tuple(retained)


def compact_network(params, retained):
    """Copy dense parameter subarrays using original hidden neuron indices."""
    layers = len(params) // 2
    if len(retained) != layers - 1:
        raise ValueError("Expected retained neuron indices for every hidden layer.")

    indices = [np.arange(params["W1"].shape[1])]
    for layer, keep in enumerate(retained, start=1):
        keep = np.asarray(keep)
        width = params[f"W{layer}"].shape[0]
        if keep.ndim != 1 or keep.size == 0 or not np.issubdtype(keep.dtype, np.integer):
            raise ValueError("Every hidden layer needs a nonempty vector of integer indices.")
        if np.any((keep < 0) | (keep >= width)) or np.unique(keep).size != keep.size:
            raise ValueError("Retained indices must be unique and within the original layer.")
        indices.append(np.sort(keep))
    indices.append(np.arange(params[f"W{layers}"].shape[0]))

    compact = {}
    for layer, (inputs, outputs) in enumerate(zip(indices, indices[1:]), start=1):
        compact[f"W{layer}"] = params[f"W{layer}"][np.ix_(outputs, inputs)]
        compact[f"b{layer}"] = params[f"b{layer}"][outputs, :]
    return compact


@dataclass(frozen=True)
class PruningPlan:
    target_reduction: float
    widths: tuple[int, ...]
    neurons_removed: tuple[int, ...]
    total_parameters: int
    baseline_parameters: int
    dense_multiply_adds_per_example: int

    @property
    def actual_reduction(self):
        return (self.baseline_parameters - self.total_parameters) / self.baseline_parameters


def _dense_counts(widths):
    weights = sum(inputs * outputs for inputs, outputs in zip(widths, widths[1:]))
    return weights + sum(widths[1:]), weights


def _proportional_removals(hidden_widths, total_removed):
    """Allocate removals by original width with a one-retained-unit cap."""
    total_width = sum(hidden_widths)
    quotas = [total_removed * width for width in hidden_widths]
    removed = [
        min(quota // total_width, width - 1)
        for quota, width in zip(quotas, hidden_widths)
    ]
    for _ in range(total_removed - sum(removed)):
        eligible = (i for i, width in enumerate(hidden_widths) if removed[i] < width - 1)
        layer = max(eligible, key=lambda i: quotas[i] - removed[i] * total_width)
        removed[layer] += 1
    return tuple(removed)


def proportional_plans(widths, target_reductions):
    """Find the nearest parameter budget among proportional allocations.

    Search every feasible total neuron count. Equal budget errors favor fewer
    removals. Equal allocation remainders favor the earlier hidden layer.
    """
    widths = tuple(widths)
    if len(widths) < 3 or any(
        not isinstance(width, (int, np.integer)) or width < 1 for width in widths
    ):
        raise ValueError("Expected positive integer widths and at least one hidden layer.")
    widths = tuple(map(int, widths))
    baseline_parameters, _ = _dense_counts(widths)
    hidden = widths[1:-1]
    candidates = []
    for total_removed in range(sum(hidden) - len(hidden) + 1):
        removed = _proportional_removals(hidden, total_removed)
        compact_widths = (widths[0], *(w - r for w, r in zip(hidden, removed)), widths[-1])
        parameters, macs = _dense_counts(compact_widths)
        candidates.append((compact_widths, removed, parameters, macs))

    plans = []
    for target in target_reductions:
        if not 0 <= target <= 1:
            raise ValueError("Parameter reduction targets must be in [0, 1].")
        target_removed = Fraction(str(target)) * baseline_parameters
        compact_widths, removed, parameters, macs = min(
            candidates, key=lambda plan: abs(baseline_parameters - plan[2] - target_removed)
        )
        plans.append(
            PruningPlan(float(target), compact_widths, removed, parameters, baseline_parameters, macs)
        )
    return tuple(plans)
