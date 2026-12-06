# Phase C experimental audit

## Scope and data boundary

The runner reproduced Phase B in an isolated output directory and verified the scientific outputs byte for byte or field for field, excluding wall-clock timing. It separately regenerated the six dense checkpoints from Phase A schedules and verified their parameter SHA-256 identifiers against Phase B. Neither reserved test set was evaluated. The diagnostics receive only the existing fit and validation arrays. The archived Letter loader uses class labels internally to reconstruct the fixed stratified split and its manifest. The Digits test member is used for byte provenance and row count without decoding test labels. The original notebook, Rice archive, and all Phase A/B files were preserved.

| Dataset | Fit | Validation | Reserved test | Selected dense architecture |
|---|---:|---:|---:|---|
| Optical Digits | 3,058 | 765 | 1,797 | 64–64–32–10 |
| Letter Recognition | 12,800 | 3,200 | 4,000 | 16–128–64–32–26 |

## Single-neuron loss damage

For every hidden neuron in all six dense checkpoints, disable only that neuron's post-ReLU activation on all fit rows. Keep all weights and biases fixed and allow subsequent activations to respond normally. Recompute mean cross-entropy and top-1 accuracy. The signed damage is ablated loss minus original loss. A negative value represents an empirical improvement from the ablation. No absolute value is applied to the measured damage.

The saved importance scores use the same definitions as Phase B. APoZ is oriented as `1 − APoZ`. Spearman correlation uses average ranks for ties within each layer and initialization. Constant score or damage vectors produce a blank correlation. Negative damage remains in the rank ordering, and descriptive layer summaries use only defined seed-level correlations. Correlations are neither pooled across layers nor given significance labels. [Per-neuron data](per_neuron_removal_damage.csv) · [Correlations](importance_damage_correlations.csv)

## Recovery protocol and the epoch discrepancy

Phase B's archived fine-tuning endpoints are **15 epochs for Digits and 20 for Letter**. The requested 200 epochs do not describe the Phase B protocol. Phase C follows the original optimizer, learning rate 0.001, batch size 256, and deterministic batch seed `2000 + initialization seed` in one continuous run. It exactly checks the archived pre-fine-tune and endpoint values for fit and validation accuracy and cross-entropy. It then retains diagnostic observations through epoch 200. Adam moments are reset only at the start of each run and carry through every later epoch. No stopping epoch was selected. The CSV records epoch 0, epoch 1, every fifth epoch, and the archive endpoint. The random curve uses draw 0 from each checkpoint and budget, fixed independently of accuracy. Phase B's comparison against random still represents all five masks. [Recovery curves](finetuning_recovery_curves.csv)

## Direct compact training and cost

The direct models use exactly the three archived compact widths for each dataset and train with seeds 2, 7, and 11. They use the same Adam baseline settings and batch shuffle seeds, without inherited weights. In policy A they use 45 epochs on Digits and 75 on Letter. Policy B extends the compact baseline schedule at learning rate 0.003 to approximately match the total affine training MAC count of the dense baseline plus archived compact fine-tuning. This policy changes the number of updates and data passes. Policy A holds baseline training epochs constant but typically performs fewer updates than training plus fine-tuning.

For an architecture with W dense weights and W₁ weights in its first affine layer, the training approximation per fit example per epoch is `3W − W₁`. It counts the affine forward pass, weight gradients, and propagating activation errors except into raw inputs. Counts omit biases, activations, Adam, scoring, validation, and calibration. Policy B rounds to the nearest whole compact epoch. The CSV separately records actual measured scratch-training time, model size, final validation CE and accuracy, and archived per-method validation and training times. Wall times use the same trainer boundaries, including periodic validation metrics, and come from separate runs. Archives use the original baseline plus fine-tune time and omit scoring. Random pruned metrics and times average the five archived masks within each seed. [Direct training results](direct_compact_training.csv)

## CPU inference measurement

The benchmark uses a MacBook Pro Mac14,9 with Apple M2 Pro and OpenBLAS 0.3.21 on one CPU BLAS thread. It times synchronous forward logits and top-1 argmax on contiguous in-memory fit inputs. It uses the seed-2 unpruned checkpoint and archived APoZ pre-fine-tune compactions, whose widths are shared by all methods at each budget. Each model and batch size receives 25 warmups. The benchmark interleaves 25 timer intervals of 20 repeated predictions in seeded random order and reports per-batch median and 10th/90th percentiles. Batch sizes are 1, 64, and 256. Preprocessing and I/O are outside the timing. Measurements characterize this CPU and inference implementation only. [Latency table](cpu_latency.csv) · [Latency figure](cpu_latency.png)

## Reproduction

From the project root, use the existing Python 3.11 environment and official UCI archives. Use fresh work directories to retain all published artifacts.

```sh
phase_b_replay="$(mktemp -d)"
phase_c_output="$(mktemp -d)"
MPLBACKEND=Agg python -m experiments.extended.phase_b.run --output-dir "$phase_b_replay"
MPLBACKEND=Agg python -m experiments.extended.phase_c.run --phase-b-replay "$phase_b_replay" --output-dir "$phase_c_output"
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
```

The pipeline records archived hashes, current source hashes, and numerical environment in the [diagnostic protocol](diagnostic_protocol.json).

The full suite passed 67 tests, including all 58 historical tests. The first Phase C attempt reached the latency export and stopped on a missing import. I corrected the import and reran the entire Phase C pipeline using the same verified Phase B replay. The successful run produced 960 ablations, 80 correlation rows, 1,260 recovery rows, 36 direct-training rows, and 24 latency conditions. SHA-256 verification covered all pre-existing files.
