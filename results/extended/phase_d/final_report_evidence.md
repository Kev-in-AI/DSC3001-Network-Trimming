# Phase D evidence for the final report

This evidence package covers the locked held-out evaluation on UCI Optical Digits and UCI Letter Recognition. Phase A selected the dense widths with validation. Phase D evaluates those fixed choices on the reserved partitions using the archived schedules and seeds 2, 7, and 11. The original Rice study is a separate archive. [Dataset, schedules, hashes, and checkpoint registry](final_locked_protocol.json) · [Verification and execution history](final_test_audit.md) · [Partition integrity receipt](test_dataset_integrity.json)

Hu et al. alternate neuron removal and retraining in *Network Trimming*. This project compares **one-shot structured neuron removal**, followed by one shared fine-tuning schedule at fixed layer widths and actual parameter budgets. It uses the Phase A/B endpoints of **15 epochs for Digits** and **20 for Letter**. Rice uses its original 200-epoch schedule. The newer Phase C continuations through 200 are validation diagnostics. [Hu et al., 2016](https://arxiv.org/abs/1607.03250)

## RQ1. Does contribution-aware pruning retain more accuracy than APoZ at matched compression?

**Yes on mean multiclass test accuracy at these budgets, with seed-level exceptions.** Contribution exceeds APoZ at all six budget pairs both immediately and after archived fine-tuning. Its advantage becomes much smaller after fine-tuning. The strongest immediate gain is **29.900 pp** at Letter 40%. The strongest fine-tuned gain is **1.683 pp** at Letter 60%. After fine-tuning, contribution trails APoZ for Letter 20% seed 11 and ties on Digits 20% seed 2. Before fine-tuning it trails APoZ for Letter 60% seed 7. This pattern differs from the separate Rice test, where APoZ led on all three seeds at the strongest budget. [Paired differences by seed and stage](paired_test_differences.csv) · [Paired test figure](contribution_vs_apoz_paired_test.png) · [Rice findings](../../final_findings.md)

| Dataset | Budget | APoZ | Contribution | Random | Incoming L2 | Taylor |
|---|---:|---:|---:|---:|---:|---:|
| Digits | 20% | 87.15 → 95.97% | 93.60 → **96.33%** | 88.21 → 95.92% | 94.38 → 96.25% | 94.29 → 96.16% |
| Digits | 40% | 69.52 → 95.34% | 86.01 → 95.99% | 73.22 → 95.26% | 75.50 → 95.94% | 80.99 → **96.03%** |
| Digits | 60% | 40.83 → 94.01% | 63.70 → 94.92% | 52.14 → 94.22% | 50.83 → **95.14%** | 56.48 → 94.97% |
| Letter | 20% | 73.31 → 95.07% | 82.18 → **95.29%** | 61.68 → 94.81% | 77.63 → 95.22% | 71.53 → 95.18% |
| Letter | 40% | 29.81 → 93.26% | 59.71 → **94.18%** | 34.78 → 93.49% | 40.88 → 93.94% | 37.49 → 93.95% |
| Letter | 60% | 18.92 → 89.68% | 29.09 → 91.37% | 17.93 → 90.53% | 20.40 → **91.64%** | 20.49 → 91.22% |

Values are seed means for immediate → fine-tuned test accuracy. Bold marks the highest fine-tuned pruning mean in that row. Contribution leads three budgets, incoming L2 two, and Taylor one. Accuracy and cross-entropy can rank models differently. For example, at Digits 20%, contribution leads accuracy while APoZ has lower mean test CE (0.148444 versus 0.157151). The dense Digits baseline averages 96.1046%, and Letter averages 95.5750%. [Six dense references](dense_test_baselines.csv) · [324 raw pruning-stage results](final_method_test_results.csv) · [Means, seed SDs, and random-draw statistics](final_method_test_summary.csv) · [Test accuracy figure](method_test_accuracy_vs_compression.png)

## RQ2. Do validation gains generalize to test?

**The sign of every mean contribution–APoZ gain holds for both stages.** The size of gains and rankings among all methods vary. After fine-tuning, the Digits 60% winner switches from contribution on validation to incoming L2 on test. The Digits 20% winner switches from Taylor to contribution. Letter retains the same winner at each budget. These are descriptive comparisons across three initializations sharing each fixed test partition.

| Dataset | Budget | Test contribution − APoZ, before (pp) | Test contribution − APoZ, after (pp) | Validation contribution − APoZ, after (pp) |
|---|---:|---:|---:|---:|
| Digits | 20% | +6.455 ± 3.837 | +0.352 ± 0.316 | +0.349 ± 0.272 |
| Digits | 40% | +16.490 ± 14.105 | +0.649 ± 0.446 | +0.261 ± 0.523 |
| Digits | 60% | +22.871 ± 10.549 | +0.909 ± 0.960 | +1.133 ± 0.302 |
| Letter | 20% | +8.875 ± 1.213 | +0.225 ± 0.517 | +0.302 ± 0.222 |
| Letter | 40% | +29.900 ± 8.630 | +0.925 ± 0.450 | +1.365 ± 0.280 |
| Letter | 60% | +10.175 ± 14.672 | +1.683 ± 1.171 | +1.240 ± 1.215 |

Random-draw uncertainty is separate from variability across trained seeds. Across seeds and budgets, within-seed mask SDs on Digits range from **2.094–11.976 pp before** and **0.265–0.943 pp after**. Letter ranges are **2.175–8.039 pp before** and **0.048–0.498 pp after**. The fine-tuned across-seed SD of the draw-averaged result is **0.295–0.322 pp** on Digits and **0.152–0.281 pp** on Letter. [Per-seed and aggregate validation/test values](validation_vs_test.csv) · [Validation versus test figure](validation_vs_test_comparison.png)

## RQ3. Does direct compact training outperform pruning and fine-tuning?

**For Letter at all three widths under both fixed scratch policies. For Digits only at the strongest budget using the secondary policy.** On validation, both scratch policies beat the best archived pruning mean at all six widths. On test, primary scratch loses to the best pruned Digits model at all three widths, by **0.594, 0.519, and 0.056 pp**. The secondary compute-matched policy gains **0.185 pp** over best pruning at Digits 60% and trails at the two lower budgets. Neither scratch schedule was chosen based on test.

| Dataset | Budget | Best archived-endpoint pruned test | Primary scratch | Secondary scratch |
|---|---:|---:|---:|---:|
| Digits | 20% | 96.33% | 95.73% | 95.77% |
| Digits | 40% | 96.03% | 95.51% | 95.83% |
| Digits | 60% | 95.14% | 95.08% | 95.33% |
| Letter | 20% | 95.29% | 95.62% | 96.06% |
| Letter | 40% | 94.18% | 94.40% | 95.05% |
| Letter | 60% | 91.64% | 93.83% | 94.92% |

At Letter 60%, primary scratch gains **2.192 pp** over best pruning at the same inference dimensions. Secondary scratch gains **3.275 pp**, with higher mean CE than primary scratch (0.318433 vs 0.253669). Training-MAC matching approximates affine training arithmetic and excludes Adam and evaluation overhead. These results do not establish a general advantage for either path. [Scratch per-seed metrics](scratch_test_comparison.csv) · [Scratch vs. pruning figure](scratch_vs_pruning_test.png)

## RQ4. What do the diagnostics explain about loss damage, recovery, and cost?

Phase C found that Taylor and contribution each exceeded APoZ in all five hidden-layer mean Spearman correlations with **fit-side single-neuron removal damage**. Taylor led in three layers and contribution in two. Phase D shows that the best score for a single-neuron diagnostic need not produce the best compact checkpoint. Multi-neuron removals can interact, and fine-tuning changes the surviving weights. Phase C trajectories show large convergence under longer fine-tuning, and Phase D confirms substantial narrowing by the original shorter endpoints on held-out data. These data support the recovery pattern and leave the specific causal mechanisms open. [Phase C removal correlations](../phase_c/importance_damage_correlations.csv) · [Phase C recovery curves](../phase_c/finetuning_recovery.png)

| Dataset | Target | Hidden widths | Parameters | Parameter reduction | Dense MACs/example | Theoretical MAC reduction |
|---|---:|---|---:|---:|---:|---:|
| Digits | Dense | 64–32 | 6,570 | 0% | 6,464 | 0% |
| Digits | 20% | 54–27 | 5,275 | 19.7108% | 5,184 | 19.8020% |
| Digits | 40% | 43–21 | 3,939 | 40.0457% | 3,865 | 40.2073% |
| Digits | 60% | 31–15 | 2,655 | 59.5890% | 2,599 | 59.7927% |
| Letter | Dense | 128–64–32 | 13,370 | 0% | 13,120 | 0% |
| Letter | 20% | 113–56–28 | 10,655 | 20.3067% | 10,432 | 20.4878% |
| Letter | 40% | 95–48–24 | 8,049 | 39.7981% | 7,856 | 40.1220% |
| Letter | 60% | 75–37–19 | 5,329 | 60.1421% | 5,172 | 60.5793% |

Phase C previously measured warm CPU inference on **Apple M2 Pro with one OpenBLAS thread**. At batch 64 the strongest compact widths reduced median forward-plus-argmax time from **33.20 to 19.66 μs** on Digits and **63.55 to 37.18 μs** on Letter. Batch-1 savings were smaller and batch-256 timings were noisier. These numbers characterize that implementation and hardware. No new latency was measured for Phase D. [Previously measured latency table](../phase_c/cpu_latency.csv) · [Previously measured latency plot](../phase_c/cpu_latency.png)

## Limitations to retain in the report

- Each task uses one validation-selected architecture and three initializations on one fixed holdout. The test confirms performance only for these frozen choices. The seed SD is descriptive.
- Fixed proportional allocation makes scores directly comparable at identical physical widths and leaves layer-budget optimization outside the study. The results apply to one-shot pruning with the archived short fine-tuning schedule.
- Digits has a writer-independent official test partition. Letter uses predefined stratified row IDs. The integrity check found 349 Letter test rows sharing a raw feature vector with a fit row and no shared source row IDs. The coarse discretized features do not identify the original raster or font-instance provenance. The locked evaluation used the complete holdout. [Integrity receipt](test_dataset_integrity.json)
- The Rice archive gives a counterexample to broad claims of contribution-aware superiority. The multiclass comparisons also show that a weight-only score can lead at strong compression and that direct training is a serious control.
