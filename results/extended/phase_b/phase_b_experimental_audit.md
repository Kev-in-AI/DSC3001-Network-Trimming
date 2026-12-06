# Phase B experimental audit

## Scope and reproduction gate

Phase B compares five one-shot hidden-neuron pruning methods on the locked Phase A selections. Optical Digits uses 3,058 fit and 765 validation rows with architecture 64–64–32–10. Letter Recognition uses 12,800 fit and 3,200 validation rows with architecture 16–128–64–32–26. The data loader, fit-only normalization, class IDs, and split hashes match Phase A. The reserved 1,797 and 4,000 test examples were never evaluated.

Phase A did not store serialized checkpoints. The runner regenerated each selected final checkpoint from seeds 2, 7, and 11 by replaying the archived Adam schedule. It checked the selected-capacity validation and fit metrics and reproduced all 36 archived APoZ and contribution pruning rows field for field apart from timing before accepting them. The Phase B comparison reuses those validated Phase A rows and their archived fine-tuning times. Each regenerated checkpoint has a SHA-256 identifier over named arrays, shapes, and canonical little-endian float64 bytes. [Protocol and exact environment](pruning_methods_protocol.json) · [Checkpoint IDs](checkpoint_reproduction.csv)

The baseline receives 45 epochs for Digits and 75 for Letter, with learning rate 0.003, batch size 256, and shuffle seed `1000 + seed`. Fine-tuning starts from each compact checkpoint with fresh Adam state, uses 15 and 20 epochs respectively at 0.001, and shuffles using `2000 + seed`. There is no method-specific tuning. All rankings use fit data wherever required. The original neuron index breaks exact deterministic score ties.

## Taylor derivative and random pairing

Taylor starts each output column with `softmax(z_i) − one_hot(y_i)`, the derivative of that example's cross-entropy. Backpropagation returns the derivative with respect to each post-ReLU activation. The ReLU gate is applied when propagating to earlier layers. Scores accumulate `sum_i abs(a_ji × dCE_i/da_ji)` in batches of 256 and divide by the total fit count once. This equals multiplying a full-fit mean-loss activation derivative by N before taking the sample average. Central finite differences perturb individual activations and check each sample's loss. The cancellation test produces products −1 and +1 with mean magnitude 1 and signed mean 0.

The random method uses five independent PCG64 streams for each dataset, initialization, and budget. The seed sequence includes the root 3812026, UCI ID, initialization seed, integer budget percentage, and draw ID 0–4. A uniform permutation per layer gives a uniform retained subset at fixed quota. The 90 random masks are averaged within each trained checkpoint before comparing with that checkpoint's APoZ. The reported seed-level SD therefore uses three paired differences. Separate mask-level SDs, minima, and maxima are reported for each checkpoint and budget. [Random variability](random_pruning_variability.csv)

## Matched physical budgets

| Dataset | Target | Compact widths | Parameters | Parameter cut | Dense MACs/example | MAC cut |
|---|---:|---|---:|---:|---:|---:|
| Digits | 20% | 64–54–27–10 | 5,275 | 19.7108% | 5,184 | 19.8020% |
| Digits | 40% | 64–43–21–10 | 3,939 | 40.0457% | 3,865 | 40.2073% |
| Digits | 60% | 64–31–15–10 | 2,655 | 59.5890% | 2,599 | 59.7927% |
| Letter | 20% | 16–113–56–28–26 | 10,655 | 20.3067% | 10,432 | 20.4878% |
| Letter | 40% | 16–95–48–24–26 | 8,049 | 39.7981% | 7,856 | 40.1220% |
| Letter | 60% | 16–75–37–19–26 | 5,329 | 60.1421% | 5,172 | 60.5793% |

Parameters include all stored weights and biases. Dense MACs use one multiply-accumulate per weight per example. Matched models physically remove neurons and preserve all output classes. The masked reference and compact model are checked on fit logits and class probabilities. Maximum observed absolute logit error was zero across all 162 reported rows.

## Validation outcomes

Cells show mean accuracy before and after fine-tuning. The full table records every seed or random draw, both losses, retained IDs, stage metrics, and fine-tuning duration. The summary ranks by mean accuracy and records paired APoZ differences with sample SD. Alphabetical method order breaks equal displayed ranks. [Per-run results](method_comparison_validation.csv) · [Complete paired summary](method_comparison_summary.csv)

| Dataset | Target | APoZ | Contribution | Random | Incoming L2 | Taylor |
|---|---:|---:|---:|---:|---:|---:|
| Digits | 20% | 88.76 → 96.69% | 94.25 → 97.04% | 90.82 → 97.04% | 95.47 → 97.17% | 95.51 → 97.25% |
| Digits | 40% | 70.46 → 96.60% | 87.06 → 96.86% | 75.80 → 96.69% | 77.91 → 96.82% | 82.57 → 96.91% |
| Digits | 60% | 43.83 → 94.90% | 65.14 → 96.03% | 55.36 → 95.70% | 53.64 → 95.82% | 59.17 → 95.99% |
| Letter | 20% | 72.03 → 94.53% | 81.41 → 94.83% | 61.03 → 94.44% | 76.21 → 94.80% | 71.22 → 94.64% |
| Letter | 40% | 28.82 → 92.34% | 59.25 → 93.71% | 34.39 → 92.88% | 40.08 → 93.56% | 37.96 → 93.11% |
| Letter | 60% | 18.89 → 89.13% | 29.10 → 90.36% | 17.71 → 90.12% | 20.46 → 91.19% | 20.58 → 90.44% |

Contribution leads on mean immediate accuracy in five of six budget pairs and on mean fine-tuned accuracy in three. Taylor leads after fine-tuning on Digits at 20% and 40%, beating contribution by 0.218 and 0.044 percentage points. Incoming-weight neuron norm leads at Letter 60%, beating contribution by 0.823 points after starting 8.646 points behind. Taylor slightly exceeds contribution after fine-tuning at this same budget, but incoming L2 beats both. These reversals make the immediate and recovered outcomes separate research questions.

Random matches contribution after fine-tuning at Digits 20% and exceeds APoZ after fine-tuning at five of six dataset-budget pairs. Within-checkpoint random-mask SDs range from 1.93–12.02 points immediately and 0.19–0.82 after fine-tuning on Digits. On Letter they range from 3.05–8.25 and 0.20–0.62 points. These results show that fine-tuning can recover much of the initial loss even for uninformed masks.

Selection overlap is the Jaccard similarity of removed original neuron IDs, exported per layer and for each random draw where applicable. Averaging across layers, budgets, and seeds, contribution versus APoZ has Jaccard 0.439 on Digits and 0.515 on Letter. Contribution versus Taylor gives 0.466 and 0.321. Those overlaps show different removal sets even in cases where final accuracy is close. [Selection overlap](method_selection_overlap.csv)

## Scoring cost and follow-up

Scoring uses one warmup and nine timed calls per method and checkpoint, interleaved on one BLAS thread. APoZ and contribution each include a separate fit forward pass. Taylor includes forward and activation-gradient passes. Random includes generating one quota-independent permutation per hidden layer. Timing excludes ranking, physical compaction, evaluation, and training. Fine-tuning time is exported separately in the per-run table. Inference latency was outside this experiment. [Scoring timings](method_scoring_cost.csv)

| Dataset | APoZ | Contribution | Random | Incoming L2 | Taylor |
|---|---:|---:|---:|---:|---:|
| Digits | 1.925 ms | 1.877 ms | 0.037 ms | 0.010 ms | 2.933 ms |
| Letter | 14.545 ms | 16.694 ms | 0.058 ms | 0.190 ms | 27.363 ms |

Entries are medians of the three checkpoint medians. Taylor cost about 1.56× and 1.64× the contribution score time in this run. The benchmark measures a one-off step and absolute times are machine-dependent. The resulting compact models have the same theoretical inference MAC count at each matched budget.

The cost and accuracy evidence favors keeping all five comparators. APoZ anchors the original research question, random measures recoverability with the same widths, and incoming L2 can be a strong inexpensive baseline. Taylor is informative as a loss-sensitive comparison, with small validation gains over contribution at some budgets and losses at others. The results do not establish a universal gain from the extra gradient pass. The same validation partitions were used for capacity selection and Phase B. Diagnostic work can next examine why some methods lose more accuracy immediately but recover better, using the persisted neuron IDs and paired checkpoint hashes. No held-out claims are warranted at this stage.

## Reproduce

From the project root with the existing Python 3.11 dependencies and archived UCI ZIPs, use a fresh output directory to retain the published Phase B files.

```sh
phase_b_output="$(mktemp -d)"
MPLBACKEND=Agg python -m experiments.extended.phase_b.run --output-dir "$phase_b_output"
python -m pytest -q
```

The complete suite passed 58 tests, including all 48 existing tests. The clean rerun reproduced checkpoints, all non-timing comparison fields, and the derived tables. The execution environment was Python 3.11.7 on macOS arm64 with NumPy 1.26.4 and OpenBLAS 0.3.21 using one BLAS thread. Checksums verified the original notebook, Rice archive, and all Phase A files.
