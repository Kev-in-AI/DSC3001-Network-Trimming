import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.extended.phase_c import run
from experiments.extended.phase_c.diagnostics import (
    correlations, neuron_damage, recovery, scratch_schedules,
    single_neuron_logits, spearman, train_scratch, training_macs_per_example,
)
from experiments.extended.phase_c.run import PHASE_B, PHASE_C, read_csv, verify_phase_b_replay
from src.extended.model import Schedule, cross_entropy, evaluate_splits, forward_logits, initialize, train
from src.pruning import compact_network


def test_specific_post_relu_ablation_matches_physical_deletion_and_preserves_weights():
    params = initialize((2, 5, 4, 3), seed=7)
    x = np.random.default_rng(11).normal(size=(2, 6))
    originals = {key: value.copy() for key, value in params.items()}
    for layer, width in enumerate((5, 4), start=1):
        for neuron in range(width):
            indices = [np.arange(5), np.arange(4)]
            indices[layer - 1] = np.delete(indices[layer - 1], neuron)
            compact = compact_network(params, indices)
            np.testing.assert_allclose(single_neuron_logits(x, params, layer, neuron),
                                       forward_logits(x, compact)[0], atol=1e-14)
    for key, value in originals.items():
        np.testing.assert_array_equal(params[key], value)
    with pytest.raises(ValueError, match="hidden-layer"):
        single_neuron_logits(x, params, 3, 0)


def test_damage_keeps_negative_cross_entropy_differences_and_accuracy_increase():
    params = {
        "W1": np.ones((1, 1)), "b1": np.zeros((1, 1)),
        "W2": np.array([[-2.], [2.]]), "b2": np.zeros((2, 1)),
    }
    x, y = np.ones((1, 3)), np.zeros(3, dtype=int)
    row, = neuron_damage((x, y), params)
    assert row["signed_ce_damage"] == cross_entropy(np.zeros((2, 3)), y) - cross_entropy(
        np.array([[-2.] * 3, [2.] * 3]), y,
    )
    assert row["signed_ce_damage"] < 0
    assert row["accuracy_change_pp"] == 100
    assert row["apoz_importance"] == 1


def test_spearman_uses_average_tie_ranks_and_preserves_undefined_layers():
    expected = np.corrcoef([1.5, 1.5, 3, 4], [4, 1.5, 1.5, 3])[0, 1]
    assert spearman([0, 0, 1, 2], [3, -2, -2, 1]) == pytest.approx(expected)
    assert spearman([1, 1, 1], [-1, 0, 1]) is None
    assert spearman([1, 2, 3], [-1, -1, -1]) is None


def test_correlations_aggregate_only_defined_seeds_and_only_within_each_layer():
    rows = []
    for seed in (2, 7, 11):
        for layer in (1, 2):
            for neuron, damage in enumerate((-1, 0, 1)):
                x = neuron if seed in (2, 7) else 1
                rows.append({
                    "dataset": "toy", "seed": seed, "layer": layer, "signed_ce_damage": damage,
                    "apoz_importance": x if layer == 1 else -x, "contribution": x,
                    "incoming_l2": x, "taylor": x,
                })
    summary = [row for row in correlations(rows)
               if row["scope"] == "seed_mean" and row["method"] == "apoz_importance"]
    assert [row["spearman_rho"] for row in summary] == pytest.approx([1., -1.])
    assert all(row["defined_seed_count"] == 2 and row["negative_damage_count"] == 3 for row in summary)


def toy_data():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3, 16))
    labels = np.tile(np.arange(3), 6)[:16]
    return SimpleNamespace(fit=(x[:, :10], labels[:10]), validation=(x[:, 10:], labels[10:]))


def test_continuous_recovery_hits_original_adam_endpoint_and_rejects_mismatch():
    data = toy_data()
    params = initialize((3, 7, 4, 3), seed=11)
    kept = ([1, 2, 4, 6], [0, 2])
    compact = compact_network(params, kept)
    schedule = Schedule(5, .003, batch_size=4, metric_interval=5)
    initial = evaluate_splits(data.fit, data.validation, compact)
    _, archive = train(data.fit, data.validation, compact, schedule, batch_seed=2011)
    counts = sum(v.size for v in compact.values())
    macs = sum(v.size for k, v in compact.items() if k.startswith("W"))
    row = {"seed": 11, "retained_original_neuron_ids": json.dumps(kept),
           "parameters": counts, "dense_macs_per_sample": macs,
           **{f"before_{k}": v for k, v in initial.items()},
           **{f"after_{k}": v for k, v in archive[-1].items() if k != "epoch"}}
    curve, _ = recovery(data, params, row, schedule, continuation_epochs=10)
    assert [r["epoch"] for r in curve] == [0, 1, 5, 10]
    assert curve[2] == archive[-1]
    with pytest.raises(ValueError, match="Phase B after mismatch"):
        recovery(data, params, {**row, "after_validation_accuracy": -1}, schedule, continuation_epochs=10)


def test_scratch_has_compact_counts_reproducibly_and_nearest_mac_budget():
    data = toy_data()
    full, widths = (3, 12, 8, 3), (3, 7, 5, 3)
    baseline, ft = Schedule(5, .003, batch_size=4), Schedule(5, .001, batch_size=4)
    schedules = scratch_schedules(full, widths, baseline, ft)
    assert schedules["same_baseline_epochs"] == baseline
    score = training_macs_per_example(widths)
    target = training_macs_per_example(full) * baseline.epochs + score * ft.epochs
    equal = schedules["matched_training_macs"]
    assert abs(equal.epochs * score - target) <= score / 2
    counts, metrics, _ = train_scratch(data, widths, baseline, seed=7)
    reply, identical, _ = train_scratch(data, widths, baseline, seed=7)
    assert counts == reply and metrics == identical
    assert counts["weights"] == 3*7 + 7*5 + 5*3
    assert counts["total_parameters"] == counts["weights"] + 7 + 5 + 3


def test_replay_rejects_corrupted_scientific_output(tmp_path):
    for name in ("pruning_methods_protocol.json", "method_comparison_summary.csv",
                 "method_selection_overlap.csv", "random_pruning_variability.csv",
                 "method_comparison_validation.csv", "checkpoint_reproduction.csv"):
        (tmp_path / name).write_bytes((PHASE_B / name).read_bytes())
    verify_phase_b_replay(tmp_path)
    (tmp_path / "method_selection_overlap.csv").write_text("bad\n")
    with pytest.raises(ValueError, match="method_selection_overlap"):
        verify_phase_b_replay(tmp_path)


def test_cpu_latency_smoke_has_matching_batch_sizes_and_ordered_quantiles(monkeypatch):
    monkeypatch.setattr(run, "BATCH_SIZES", (1, 4))
    monkeypatch.setattr(run, "REPEATS", 3)
    monkeypatch.setattr(run, "CALLS", 2)
    full = initialize((3, 6, 3), seed=2)
    cases = {0.6: [{"method": "apoz", "actual_parameter_reduction": ".6",
                    "retained_original_neuron_ids": "[[0, 2]]"}]}
    timings = run.latency("toy", toy_data(), full, cases, {"architecture": "test"})
    assert {(row["target_parameter_reduction"], row["batch_size"]) for row in timings} == {
        (0, 1), (0, 4), (0.6, 1), (0.6, 4),
    }
    for row in timings:
        assert 0 < row["p10_us_per_batch"] <= row["median_us_per_batch"] <= row["p90_us_per_batch"]


def test_published_phase_c_output_schema_and_holdout_boundary():
    protocol = json.loads((PHASE_C / "diagnostic_protocol.json").read_text())
    assert protocol["test_evaluated"] is False
    assert protocol["recovery"]["phase_b_endpoint_epochs"] == {"optdigits": 15, "letter": 20}
    expected = {
        "per_neuron_removal_damage.csv": (960, "signed_ce_damage"),
        "importance_damage_correlations.csv": (80, "spearman_rho"),
        "finetuning_recovery_curves.csv": (1260, "archive_endpoint_verified"),
        "direct_compact_training.csv": (36, "scratch_training_macs"),
        "cpu_latency.csv": (24, "median_us_per_batch"),
    }
    for name, (count, field) in expected.items():
        rows = read_csv(PHASE_C / name)
        assert len(rows) == count and field in rows[0]
        assert not any(k.startswith("test_") for k in rows[0])
    curves = read_csv(PHASE_C / "finetuning_recovery_curves.csv")
    assert all(r["archive_endpoint_verified"] == "True" for r in curves)
    for r in curves:
        assert (r["diagnostic_continuation"] == "True") == (
            int(r["epoch"]) > int(r["archived_endpoint_epoch"])
        )
