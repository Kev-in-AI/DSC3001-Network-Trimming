# Beyond Zero Activations — Final experimental findings

**Research question.** Does contribution-aware structured neuron pruning retain better accuracy than APoZ at matched physical parameter budgets?

## Motivation and method

Hu et al. (2016) rank low-use neurons by Average Percentage of Zeros (APoZ) and iteratively prune and retrain. APoZ counts the frequency of zero post-ReLU outputs. Two neurons with the same zero frequency can differ in how strongly they activate and how much they affect the next layer. [Network Trimming, §§3.1–3.2](https://arxiv.org/abs/1607.03250)

Our score multiplies a neuron’s mean absolute post-ReLU activation by the L2 norm of its outgoing weight column, `S_j = mean_x(abs(a_j(x))) × ||W_next[:, j]||₂`. With other activations fixed, removing neuron `j` changes the next layer’s preactivation by `−a_j(x) W_next[:, j]`. Averaging the norm of this change yields the score exactly. The score is a local proxy for downstream importance. Several removals can interact, and the next layer’s perturbation does not directly determine classification accuracy.

## Locked experiment

UCI Rice contains 3,810 examples with seven features from two classes. The NumPy MLP uses widths 7–25–50–50–25–1, ReLU hidden layers, a sigmoid output, and float64 parameters. The original stratified split and the fit/validation split both use seed 42. Fit has 2,438 examples, validation 610, and TEST 762. The scaler fits on the fit partition alone.

For each initialization seed 2, 7, and 11, train one unpruned model on fit for 1,000 full-batch gradient steps at learning rate 0.01. Compute both scores once on fit from the same checkpoint. Each method removes neurons within layers using the same fixed proportional allocation. APoZ prunes high scores and contribution prunes low scores. Exact ties prune smaller original neuron indices first. Compact arrays physically drop the corresponding rows, columns, and biases.

Evaluate the 18 compact models immediately after pruning and after exactly 200 more full-batch steps from their inherited weights, using only fit data and the same learning rate. Test accuracy uses a probability threshold strictly above 0.5 for class 1. BCE is mean natural-log binary cross-entropy. Paired differences subtract APoZ accuracy from contribution accuracy within seed and budget. Report the three-seed mean and sample SD. The two ablations remain part of the validation study. [Locked protocol](tables/final_protocol.json)

| Target | Hidden widths | Stored parameters | Parameter reduction | Dense MACs/example | Theoretical MAC reduction |
|---:|---|---:|---:|---:|---:|
| Unpruned | 25, 50, 50, 25 | 5,351 | 0% | 5,200 | 0% |
| 20% | 22, 44, 45, 22 | 4,248 | 20.612970% | 4,114 | 20.884615% |
| 40% | 19, 38, 39, 19 | 3,213 | 39.955149% | 3,097 | 40.442308% |
| 60% | 15, 31, 31, 16 | 2,137 | 60.063540% | 2,043 | 60.711538% |

## Final TEST findings

The fit-only unpruned models scored **692/762 (90.8136%)**, **685/762 (89.8950%)**, and **687/762 (90.1575%)** for seeds 2, 7, and 11. The older teaching baseline scored 691/762 after training on all 3,048 original training rows and is archived separately. [Complete TEST results and BCE](tables/final_test_results.csv)

| Target | TEST before, mean ± SD (pp) | TEST after, mean ± SD (pp) | VALIDATION after, mean ± SD (pp) |
|---:|---:|---:|---:|
| 20% | −0.044 ± 0.076 | +0.044 ± 0.076 | 0.000 ± 0.000 |
| 40% | +0.044 ± 0.200 | +0.044 ± 0.330 | 0.000 ± 0.000 |
| 60% | +0.087 ± 0.401 | −0.306 ± 0.076 | +0.164 ± 0.434 |

The small post-fine-tuning validation advantage at 60% reversed on TEST. APoZ averaged **91.1199%** versus **90.8136%** for contribution, with APoZ ahead by **2, 2, and 3 correct predictions** at seeds 2, 7, and 11. Contribution nevertheless had lower mean TEST BCE at that budget (**0.249098** versus **0.253479**). BCE and thresholded accuracy capture different properties of the predictions.

After fine-tuning, contribution beat APoZ at seed 7 and the 20% target and at seed 11 and the 40% target. It lost at seed 7 and the 40% target and in all three 60% comparisons. Three pairs tied. Before fine-tuning, contribution won two pairs, lost three, and tied four. Both compact methods after fine-tuning exceeded their own unpruned TEST accuracy in every pair. The comparison to those unpruned baselines also includes 200 additional updates, so it does not isolate the effect of pruning on accuracy. [Paired TEST results](tables/final_test_summary.csv) · [TEST accuracy figure](figures/test_accuracy_after_fine_tune.png)

## What overlap tells us

At seed 2 and the 20% and 40% targets, both methods removed the same IDs and produced identical TEST probabilities before and after fine-tuning. Across the study, 19 of 27 selection exchanges occurred in the first hidden layer. The fourth layer always agreed. Seven of 36 layer cutoffs split an exact APoZ tie, yet changing only that tie-break would eliminate none of the observed exchanges. Different rankings therefore changed which neurons were removed in several runs. Whether those changes helped depended on the seed, budget, and metric. [Fit-calibration overlap](tables/selection_overlap.csv)

## Limitations and next experiments

The comparison uses one dataset, one MLP architecture, one split, three initialization seeds, and fixed proportional layer allocations. It studies one-shot pruning with one fine-tune stage. Hu et al. used iterative pruning and retraining. MACs estimate dense arithmetic and say nothing directly about measured latency. Treat the seed means and SDs as descriptive.

Future studies could repeat the same paired design across datasets, architectures, and more seeds, compare one-shot with iterative pruning, and match the extra 200 updates in an unpruned control. A timed inference benchmark could test whether the physical parameter and MAC savings translate to lower latency.

## Verification

Run `python -m src.final_evaluation --freeze`, then `MPLBACKEND=Agg python -m src.final_evaluation` and `python -m pytest -q` from the project root. The protocol was written before TEST scoring. The runner reproduced primary validation rows, selection IDs and ties, paired statistics, and fit-loss histories exactly before transforming the held-out features. It recorded 39 TEST metric rows and 29,718 predictions. Checksums confirmed that the original notebook and Step 1–3 archives were preserved. Execution used Python 3.11.7, NumPy 1.26.4, and OpenBLAS 0.3.21 with one BLAS thread on macOS arm64. The sandbox prevented a Jupyter kernel from binding its socket. The Python runner performed the evaluation and the exported notebook cells loaded the outputs. [Protocol and full environment](tables/final_protocol.json)
