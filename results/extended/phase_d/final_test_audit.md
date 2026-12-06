# Phase D held-out test audit

## Freeze and replay

The only training in Phase D ran during the freeze stage, using the unchanged fit-only trainer and its archived validation logging. Six dense models were regenerated and matched their Phase B parameter SHA-256 identifiers. Rankings were recomputed on fit data, and every deterministic selection and all five random draws matched the original retained neuron IDs at all three budgets. The 324 before/after pruning configurations matched the archived Phase B fit and validation top-1 accuracy and cross-entropy exactly. Both scratch schedules matched all four archived fit/validation metrics and the epoch for each of 36 Phase C configurations. Historical per-example validation predictions were never serialized, so exact replay was established from the archived aggregate metrics, retained IDs and dense checkpoint hashes.

The freeze stage saved the 366 rebuilt model states in a regenerable cache outside the repository. It recorded hashes of the checkpoint cache and each checkpoint's arrays, plus code, protocol, data archives and relevant archived inputs. The protocol was written exclusively before held-out scoring and made read-only. The scoring command checks provenance, byte hashes, the environment and all loaded parameter hashes. It writes a scoring receipt and refuses another evaluation in the same output directory. The scoring command performs no training. [Frozen method and checkpoint registry](final_locked_protocol.json) · [Scoring receipt](test_dataset_integrity.json)

## Partition integrity

| Dataset | Fit | Validation | Held-out test | Boundary |
|---|---:|---:|---:|---|
| Optical Digits | 3,058 | 765 | 1,797 | Official writer-independent test file kept separate from the original training file |
| Letter Recognition | 12,800 | 3,200 | 4,000 | Original two-stage stratification using seed 42 and archived ordered row-index hashes |

Letter's archived loader uses labels when reconstructing the predefined stratified row IDs and class-count metadata. This role is limited to assigning partitions. The held-out indices and class counts verified against Phase A, and the fit, validation, and test source rows are disjoint. Both scalers match the archived fit means and scales exactly. Test rows contributed neither features nor labels to training, normalization, calibration, model selection, checkpoint choice, or pruning scores. The receipt lists counts of test rows whose **raw feature vectors** equal any fit vector. These are separate source rows in a discretized representation. Raw-vector equality alone cannot establish common underlying images or provenance.

## Locked endpoints and summaries

Primary pruning compares raw compaction and the archived fine-tune endpoint of 15 epochs for Digits or 20 for Letter. Phase C's 200-epoch continuations remain diagnostic. Primary scratch uses the baseline epoch count. The approximate training-MAC-matched schedule is a secondary scratch comparison. Model rankings use mean top-1 accuracy for descriptive reporting. Exact count, natural-log cross-entropy, actual stored parameters including biases, dense MACs per example, and fit/validation references are exported for each configuration. Scratch accuracy differences use fine-tuned APoZ at the same width when reporting an APoZ comparison. Seed-matched dense accuracy is the reference for baseline differences.

Each group of five random masks is averaged within its trained seed before calculating means and sample SDs across three seeds. The table preserves all draw-level results and separately reports variability among masks within seeds. Test outcomes did not change models, schedules, seeds, metrics, or endpoints.

## Reproduction

Use the matching archived numerical environment and existing UCI archives. Produce a new output directory and cache to preserve the original held-out receipt and artifacts.

```sh
phase_d_output="$(mktemp -d)"
phase_d_cache="$(mktemp -d)"
PYTHONDONTWRITEBYTECODE=1 python -m experiments.extended.phase_d.run freeze \
  --output-dir "$phase_d_output" --cache-dir "$phase_d_cache"
MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 python -m experiments.extended.phase_d.run score \
  --output-dir "$phase_d_output" --cache-dir "$phase_d_cache"
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
```

## Actual execution and checksums

The protocol was frozen at 22:18:28 HKT on 6 December 2026. Verified scoring began at 22:18:42 HKT. The UTC timestamps and lock SHA-256 are recorded in the protocol and receipt. Both commands completed without errors. The run used Python 3.11.7, NumPy 1.26.4, SciPy 1.11.4, scikit-learn 1.4.2, Matplotlib 3.8.0, and OpenBLAS 0.3.21 with one BLAS thread on macOS arm64. The full suite passed 72 tests in 8.85 seconds, including all 67 historical tests. All 103 pre-existing files verified byte for byte, including the professor's notebook and Rice and Phases A–C source and results.

The 366 scored configurations comprise six dense references, 162 pruned models at two stages, and 36 scratch models. The output contains 48 paired APoZ–contribution rows and 296 seed-level and aggregate validation/test rows. No held-out scoring command was repeated. The complete methodology and evaluation outcomes are indexed in [final report evidence](final_report_evidence.md).

SHA-256 of the published Phase D outputs, excluding this audit itself.

```text
e60543c4247020773dd993a670e314cd77ef52ab25ebffac461fe4d20261bf47  final_locked_protocol.json
b7999d86ad6e1c46075f44e27ae6f9ec6649cab25cc6503d8dc9eceffc4f8bdf  test_dataset_integrity.json
abde4df6a70af467876773797224dc0f5befce22a94f7a29d8cb9220f0616431  dense_test_baselines.csv
89a2dc5050ab088d4453345ffc80cd91d60b7443e0acd08410c6a25a130b8b22  final_method_test_results.csv
ea068c58a135687a8bfd515d83bde12a0cec7e61dff47248ecc67b6bbbda1d03  final_method_test_summary.csv
26f2d0ef2b1852942ce781f7dd6107e0e58cfc3e502c34d28bcb0df8c11a6fb0  paired_test_differences.csv
72e3a182893ad8b5a0da41662beb3a2d56ac392d2bf80dd37abfaf15dcf2b3dd  scratch_test_comparison.csv
f0f9a44fb8ed4f67cecf2c09e0ad339e7f39180d14bff72653845851dd67aa3a  validation_vs_test.csv
f4879931435e6c299d1bcb9e7b6892be66415f8f455dd33f4e6e57973bbbb0df  contribution_vs_apoz_paired_test.png
f200f63ec826daad695dda27e4480a78d136ea2b130f12c444f8ddbb09a36177  method_test_accuracy_vs_compression.png
040cd337846920df2c9e8eeb830fd3f9be169cb1e6f85d492bbc0b5a378dc993  scratch_vs_pruning_test.png
6010b2ba40377f9b18b74f5e944d3f8d4faf8644265b2eaef5b25c2d2d906717  validation_vs_test_comparison.png
e4eaaf79acc9cb47619cf2d82ff4fc127eea81df29470462fe8352f0e3b455cf  final_report_evidence.md
```
