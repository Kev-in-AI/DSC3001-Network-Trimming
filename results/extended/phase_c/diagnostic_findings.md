# Phase C diagnostic findings

The evidence is fit-only for individual-neuron ablations and validation-only for model comparisons. Neither reserved test partition was scored.

## RQ1. Does the importance score predict removal damage?

Across **960 single-neuron removals**, 955 increased fit cross-entropy and five left it unchanged at the recorded precision. No negative changes were observed. The implementation preserves signed damage, and a synthetic test verifies that a helpful ablation produces a negative value. All 60 within-layer seed-level correlations were defined.

| Dataset | Hidden layer | 1 − APoZ | Contribution | Incoming L2 | Taylor |
|---|---:|---:|---:|---:|---:|
| Digits | 1 | 0.017 | 0.496 | 0.397 | **0.772** |
| Digits | 2 | 0.274 | 0.592 | 0.504 | **0.784** |
| Letter | 1 | 0.102 | **0.550** | 0.470 | 0.526 |
| Letter | 2 | −0.002 | 0.317 | 0.379 | **0.406** |
| Letter | 3 | 0.483 | **0.678** | 0.488 | 0.572 |

Each entry averages the three seed-level Spearman correlations for that layer. Taylor led in three layer means and contribution in two. Both beat APoZ in every layer mean. Contribution ranks the magnitude of the direct preactivation perturbation in the next layer. The perturbation's direction, downstream ReLU gates, and the example's class also influence task loss. That distinction is consistent with the varying rank correlations, although these correlations cannot establish which factor caused the gaps. Multiple removals can interact, so these ranks do not predict the effect of removing a group or retraining. [Per-seed ranks](importance_damage_correlations.csv) · [Correlation figure](importance_vs_damage.png)

## RQ2. Why does accuracy converge after fine-tuning?

At the strongest budget, different masks began far apart and moved into a range below one percentage point by epoch 200. The fixed random reference is **draw 0** from each archived checkpoint and budget. Its trajectory describes those three masks.

| Dataset | Method | Immediate validation accuracy | Archived endpoint | Epoch 200 | Gain, 0 to 200 (pp) |
|---|---|---:|---:|---:|---:|
| Digits | APoZ | 43.83% | 94.90% | 96.47% | +52.64 |
| Digits | Contribution | 65.14% | 96.03% | 96.86% | +31.72 |
| Digits | Random draw 0 | 53.90% | 96.43% | 97.34% | +43.44 |
| Digits | Incoming L2 | 53.64% | 95.82% | 96.91% | +43.27 |
| Digits | Taylor | 59.17% | 95.99% | 96.99% | +37.82 |
| Letter | APoZ | 18.89% | 89.13% | 93.73% | +74.84 |
| Letter | Contribution | 29.10% | 90.36% | 93.38% | +64.27 |
| Letter | Random draw 0 | 16.10% | 89.85% | 93.83% | +77.73 |
| Letter | Incoming L2 | 20.46% | 91.19% | 94.26% | +73.80 |
| Letter | Taylor | 20.58% | 90.44% | 93.47% | +72.89 |

Phase B ended at epoch **15 for Digits** and **20 for Letter**. All 30 selected trajectories matched archived epoch 0 and the corresponding final epoch exactly on fit and validation accuracy and cross-entropy. Epoch 200 is the endpoint of a separate diagnostic continuation with the same batch stream, learning rate, and continuous Adam state.

The gap between method means fell from **21.31 to 1.53 to 0.87 points** on Digits and **13.00 to 2.06 to 0.89** on Letter across immediate, archived and 200-epoch evaluations. The largest immediate losses left more room for recovery. Successful training from scratch at the same widths is consistent with the remaining architecture having enough capacity. These observations do not establish which learned features compensated for the removals. Mean validation CE rose from epoch 100 to 200 for every method on both datasets, even as some accuracies improved. The continuation is diagnostic and gives no basis for choosing a stopping epoch. [All fit and validation checkpoints](finetuning_recovery_curves.csv) · [Recovery figure](finetuning_recovery.png)

## RQ3. Does dense training followed by pruning beat direct compact training?

Both direct-training policies exceeded the best archived pruned mean validation accuracy at every matched final width. The reference is the best mean among the five Phase B pruning methods at the archived endpoint, used descriptively. The scratch policies use the same batch size, Adam settings, initialization seeds, and baseline learning rate. The compute-matched column adds scratch epochs to reach the estimated total MAC budget of dense training plus archived fine-tuning.

| Dataset | Target | Parameters | MACs/example | Best archived pruned | Scratch, baseline epochs | Scratch, matched training MACs (epochs) |
|---|---:|---:|---:|---:|---:|---:|
| Digits | 20% | 5,275 | 5,184 | 97.25% | 97.47% | 97.60% (72) |
| Digits | 40% | 3,939 | 3,865 | 96.91% | 96.99% | 97.17% (93) |
| Digits | 60% | 2,655 | 2,599 | 96.03% | 97.08% | 97.12% (133) |
| Letter | 20% | 10,655 | 10,432 | 94.83% | 95.08% | 95.14% (115) |
| Letter | 40% | 8,049 | 7,856 | 93.71% | 94.15% | 94.89% (147) |
| Letter | 60% | 5,329 | 5,172 | 91.19% | 93.53% | 94.23% (215) |

At the strongest Letter budget, the direct baseline-epoch policy improved mean accuracy by **2.34 pp** over the best archived pruned method and used about **35%** of its estimated training MACs. Their mean training times were **1.89 s** for scratch and **3.63 s** for the archived incoming-L2 pipeline. The compute-matched scratch run took **5.56 s** on average even though its estimated affine MAC count was within 1% of the prune-and-tune budget. Adam overhead, number of updates, and evaluation are outside that approximation. At this budget the longer scratch run also had worse validation CE (0.3483) than either the shorter scratch run (0.2637) or the best-accuracy archived pruned model (0.2898). Direct training's validation accuracy supports questioning whether dense training is necessary for these compact widths under the tested schedules. It does not establish that scratch would beat a prune-and-tune pipeline given the 200-epoch continuation or an independently selected schedule. [Per-seed accuracy, CE, MACs and times](direct_compact_training.csv) · [Matched-width figure](pruned_vs_scratch.png)

## CPU measurements and report use

On Apple M2 Pro with one BLAS thread and batch size 64, the strongest compact model reduced median inference time from **33.20 to 19.66 μs** on Digits and **63.55 to 37.18 μs** on Letter. Batch-1 differences were smaller and batch-256 timings were noisier. These are warm, synchronous forward-plus-argmax timings on this machine. They exclude preprocessing and I/O. [Latency measurements](cpu_latency.csv)

The report can use one figure for each diagnostic question and present the three conclusions above as fit or validation evidence. The same validation splits guided capacity selection, and there are only three initialization seeds. Before held-out evaluation, specify the primary methods, direct-training comparator, checkpoint endpoints, budgets, metrics, and aggregation rules. Treat epoch 200 as a diagnostic endpoint unless a future protocol explicitly defines it as a prospective comparison.
