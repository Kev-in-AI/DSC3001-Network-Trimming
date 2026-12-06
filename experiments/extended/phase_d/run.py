"""Freeze the multiclass protocol, then score its verified cache exactly once per output directory."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from experiments.extended.pilot import OUTPUT_DIR, _csv
from experiments.extended.phase_b.run import normalize
from src.data import PROJECT_ROOT

from .checkpoints import (
    CACHE, PHASE_D, PRIMARY_POLICY, SECONDARY_POLICY,
    assert_provenance, inputs_hashes, rebuild, sha, verified_cache,
)
from .evaluation import aggregate, load_verified_holdout, paired_differences, score

LOCKFILE = "final_locked_protocol.json"
INTEGRITY = "test_dataset_integrity.json"


def write_once(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def environment():
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        **{name: version(name) for name in ("numpy", "scipy", "scikit-learn", "matplotlib", "threadpoolctl")},
        "blas": [{k: v for k, v in library.items() if k != "filepath"}
                 for library in threadpool_info() if library["user_api"] == "blas"],
    }


def freeze(out, cache):
    if (out / LOCKFILE).exists() or (out / INTEGRITY).exists() or cache.exists():
        raise FileExistsError("Use a fresh cache directory and a new output directory for reproduction.")
    phase_b, phase_c, datasets, entries, arrays = rebuild()
    np.savez(cache, **arrays)
    hashes = inputs_hashes()
    for name, digest in {
        **phase_b["phase_a_settings"]["source_sha256"],
        **phase_b["source_sha256"],
        **phase_c["source_sha256"],
    }.items():
        hashes[name] = digest
    assert_provenance(hashes)
    write_once(out / LOCKFILE, {
        "frozen_at_utc": timestamp(),
        "study": "Phase D one-time locked held-out test evaluation",
        "test_predictions_made_at_freeze": False,
        "environment": environment(),
        "input_sha256": hashes,
        "checkpoint_cache_sha256": sha(cache),
        "checkpoints": entries,
        "dataset_manifest": {key: value.manifest for key, value in datasets.items()},
        "settings": phase_b,
        "decisions": {
            "model_selection": "Use Phase A validation-selected widths and checkpoints; no test-based changes.",
            "archived_fine_tune_epochs": {"optdigits": 15, "letter": 20},
            "phase_c_epoch_200": "Diagnostic only; excluded from held-out scoring.",
            "scratch_primary": PRIMARY_POLICY,
            "scratch_secondary": SECONDARY_POLICY,
            "dense_models": "Seed-matched unpruned references for all accuracy deltas.",
            "phase_b_metric_replay": "Exact fit and validation accuracy/CE and retained IDs, "
            "plus SHA-256 for the dense weights. Historical per-row validation predictions were not serialized.",
            "phase_c_scratch_replay": "Exact archived fit/validation accuracy, CE and epoch for both schedules.",
            "test_metrics": "Argmax with smallest class ID on exact ties. Correct count, accuracy, "
            "mean natural-log multiclass CE, parameters including biases and one dense MAC per weight.",
            "delta_vs_apoz": "Same dataset, initialization, budget and stage. Scratch uses fine-tuned APoZ.",
            "aggregation": "Random masks averaged within initialization before three-seed means and "
            "sample SD. Retain raw draws and report within-seed mask variance separately.",
            "interpretation": "Leaderboard is descriptive; compare fixed validation and test pairs. "
            "No significance claim, extra seeds, or method and endpoint selection from test.",
            "partition_boundary": "Letter labels are used only for the pre-existing stratification "
            "and subsequent held-out scoring of designated rows. Scaler fits on fit only.",
        },
        "reproduce": [
            'phase_d_output="$(mktemp -d)"', 'phase_d_cache="$(mktemp -d)"',
            'python -m experiments.extended.phase_d.run freeze --output-dir "$phase_d_output" --cache-dir "$phase_d_cache"',
            'MPLBACKEND=Agg python -m experiments.extended.phase_d.run score --output-dir "$phase_d_output" --cache-dir "$phase_d_cache"',
            "python -m pytest -q",
        ],
    })
    print(f"Frozen {len(entries)} verified checkpoints before test scoring. Protocol SHA-256 {sha(out / LOCKFILE)}",
          flush=True)


def score_once(out, cache):
    path = out / LOCKFILE
    if (out / INTEGRITY).exists():
        raise FileExistsError("This output directory already has a held-out scoring receipt.")
    lock = json.loads(path.read_text(encoding="utf-8"))
    if normalize(environment()) != lock["environment"] or lock["test_predictions_made_at_freeze"] is not False:
        raise ValueError("Evaluation environment or lock state differs.")
    assert_provenance(lock["input_sha256"])
    arrays = verified_cache(lock, cache)
    datasets, integrity = {}, {}
    for name, manifest in lock["dataset_manifest"].items():
        datasets[name], integrity[name] = load_verified_holdout(name, manifest)
    write_once(out / INTEGRITY, {
        "scoring_started_at_utc": timestamp(), "verified_lock_sha256": sha(path),
        "cached_checkpoints_verified": len(arrays), "reserved_partitions": integrity,
        "audit_note": "Letter stratification was predefined with seed 42. Test row IDs are disjoint "
        "from fit and validation, and only fit rows influence scaling, training and scoring rules. "
        "Equal vectors from distinct source rows are collisions in the supplied feature representation.",
    })
    rows = score(lock["checkpoints"], arrays, datasets)
    all_summary = aggregate(rows)
    paired = paired_differences(all_summary)
    _csv(out / "dense_test_baselines.csv", [r for r in rows if r["stage"] == "dense"])
    _csv(out / "final_method_test_results.csv", [r for r in rows if r["stage"] in ("before", "after")])
    _csv(out / "final_method_test_summary.csv", [r for r in all_summary if r["stage"] in ("before", "after")])
    _csv(out / "paired_test_differences.csv", paired)
    _csv(out / "scratch_test_comparison.csv", [r for r in rows if r["stage"] == "scratch"])
    _csv(out / "validation_vs_test.csv", all_summary)
    from .figures import write_figures
    write_figures(out, all_summary, paired)
    print(f"Scored {len(rows)} locked model configurations. No training occurred in the score command.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score"))
    parser.add_argument("--output-dir", type=Path, default=PHASE_D)
    parser.add_argument("--cache-dir", required=True, type=Path)
    args = parser.parse_args()
    out, cache_dir = args.output_dir.resolve(), args.cache_dir.resolve()
    if out == OUTPUT_DIR or out in OUTPUT_DIR.parents or (OUTPUT_DIR in out.parents and out != PHASE_D):
        raise ValueError("Use the Phase D directory or a separate working directory.")
    if cache_dir == PROJECT_ROOT or PROJECT_ROOT in cache_dir.parents:
        raise ValueError("Keep the reconstructible checkpoint cache outside the repository.")
    out.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        (freeze if args.action == "freeze" else score_once)(out, cache_dir / CACHE)


if __name__ == "__main__":
    main()
