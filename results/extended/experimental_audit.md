# Phase A experimental audit

This extension investigates whether the Rice conclusions carry over to multiclass tasks and uses a capacity pilot to justify the model on each dataset. It applies one-shot APoZ-based structured pruning and the contribution score from the Rice project. Hu et al. used repeated pruning and retraining. [Hu et al. (2016)](https://arxiv.org/abs/1607.03250)

## Data and leakage controls

Both official ZIPs are preserved byte for byte under `experiments/extended/data/`. The SHA-256 identifiers, per-member hashes, ZIP timestamps, label mappings, class counts, split-index hashes, and fit-only scaler statistics are recorded in the [dataset manifest](dataset_manifest.json). The preserved archives retain the original record ordering. The class histograms below give the range of examples per class within each partition.

| Dataset | Features | Classes | Fit rows (class range) | Validation rows (class range) | Reserved test rows (class range) |
|---|---:|---:|---:|---:|---:|
| UCI Optical Recognition of Handwritten Digits, ID 80 | 64 | 10 | 3,058 (301–311) | 765 (75–78) | 1,797 (174–183) |
| UCI Letter Recognition, ID 59 | 16 | 26 | 12,800 (470–520) | 3,200 (117–130) | 4,000 (147–163) |

- **Optical Digits** uses the 64-feature release, retaining the official writer-independent `optdigits.tes` file. We stratify the 3,823 rows from `optdigits.tra` 80/20 with seed 42. The official test file was hashed and line-counted. Its class histogram comes from UCI and its feature values were never parsed. The fit and validation split is row-stratified. Only the official test split is guaranteed writer-independent. [Alpaydin and Kaynak (1998), UCI](https://doi.org/10.24432/C50P49)
- **Letter Recognition** uses a fixed stratified 80/20 development/test split and a second stratified 80/20 split within development, both with seed 42. The authors describe using the first 16,000 records for training. This project uses class stratification to balance the three partitions. Labels A–Z map to 0–25 and the original row order is preserved in the archive. [Slate (1991), UCI](https://doi.org/10.24432/C5ZP40)

Both datasets are CC BY 4.0. There are no missing values in the parsed rows. UCI documents no missing values in the digits test set. A float64 `StandardScaler` fits on fit rows and transforms fit and validation. It uses unit scale for the two constant fit features in digits, at zero-based indices 0 and 39. Test rows contribute no training, preprocessing, calibration, selection, or prediction metrics.

## Training and capacity selection

The extension uses float64 ReLU MLPs with a multiclass log-softmax and mean natural-log cross-entropy. Training uses Adam with a batch size of 256, a fresh deterministic permutation each epoch, beta values 0.9 and 0.999, epsilon `1e-8`, and no weight decay. Init seeds are 2, 7, and 11. The initialization uses He variance on ReLU layers, inverse fan-in variance on logits, and zero biases. The batch shuffle seed is 1000 plus the initialization seed for capacity and 2000 plus the seed for fine-tuning. The shared fit/validation schedule uses 45 epochs on digits and 75 on letters at learning rate 0.003. Fine-tuning uses 15 and 20 epochs respectively at 0.001, with Adam state reset. Both methods get the same number and order of fit examples within a seed. All results use final checkpoints. Curves log epoch 1, every fifth epoch, and the last epoch. [Pilot protocol and environment](pilot_protocol.json)

This schedule gives the larger, 26-class task more passes over the training data. Mini-batching keeps all runs practical on CPU. Candidates within each dataset use the same passes and batch schedule. Individual architectures use different arithmetic per batch. Timing includes fit and validation metric checkpoints and varies by environment.

The prespecified selection rule picks the smallest network within 0.5 percentage points of the best mean final validation accuracy over three seeds. The choices below were written before the pruning pilot. Neither held-out set was scored.

| Dataset | Candidate widths | Parameters | Dense MACs/example | Fit acc. | Val. acc. | Fit CE | Val. CE | Mean s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Digits | 64–32–16–10 | 2,778 | 2,720 | 99.98% | 96.69% | 0.00603 | 0.14374 | 0.14 |
| Digits | **64–64–32–10** | **6,570** | **6,464** | 100.00% | 97.12% | 0.00190 | 0.17376 | 0.21 |
| Digits | 64–128–64–32–10 | 18,986 | 18,752 | 100.00% | 97.47% | 0.00032 | 0.18667 | 0.53 |
| Letter | 16–32–16–26 | 1,514 | 1,440 | 92.49% | 89.41% | 0.23909 | 0.35791 | 0.99 |
| Letter | 16–64–32–26 | 4,026 | 3,904 | 98.80% | 93.22% | 0.04816 | 0.22075 | 1.45 |
| Letter | **16–128–64–32–26** | **13,370** | **13,120** | 99.69% | 95.01% | 0.01012 | 0.22666 | 3.33 |

On digits, large adds 12,416 parameters and only 0.349 percentage points over medium. Its validation cross-entropy is worse even as fit cross-entropy falls nearly to zero. At a 1-point margin, small would be selected and has the best validation CE. On letters, large adds 1.792 points over medium and wins for each seed. Its 4.68-point fit–validation gap and slightly worse CE than medium indicate some overfitting under this schedule even though its top-1 accuracy is higher. Selection is based on accuracy. The selection file shows sensitivity at margins of 0, 0.5, and 1 point and gives the best accuracy capacity for each seed. [Capacity selection](selected_architectures.json) · [Capacity results](capacity_pilot.csv) · [Curves](capacity_learning_curves.png)

## Matched-width validation pruning

For a given dataset, seed, and budget, both methods rank the same fit activations from the same champion unpruned checkpoint. Both use the archived Rice proportional planner and deterministic tie-break by original neuron index. Compaction preserves all output classes. It physically selects dense weight rows, dense columns, and retained biases. Each model is verified against a masked reference on fit inputs. All 36 cases had zero maximum absolute logit error in this run.

| Dataset | Target | Compact widths | Parameters | Param. cut | Dense MACs | MAC cut | Before APoZ / Contribution | After APoZ / Contribution |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Digits | 20% | 64–54–27–10 | 5,275 | 19.7108% | 5,184 | 19.8020% | 88.76% / 94.25% | 96.69% / 97.04% |
| Digits | 40% | 64–43–21–10 | 3,939 | 40.0457% | 3,865 | 40.2073% | 70.46% / 87.06% | 96.60% / 96.86% |
| Digits | 60% | 64–31–15–10 | 2,655 | 59.5890% | 2,599 | 59.7927% | 43.83% / 65.14% | 94.90% / 96.03% |
| Letter | 20% | 16–113–56–28–26 | 10,655 | 20.3067% | 10,432 | 20.4878% | 72.03% / 81.41% | 94.53% / 94.83% |
| Letter | 40% | 16–95–48–24–26 | 8,049 | 39.7981% | 7,856 | 40.1220% | 28.82% / 59.25% | 92.34% / 93.71% |
| Letter | 60% | 16–75–37–19–26 | 5,329 | 60.1421% | 5,172 | 60.5793% | 18.89% / 29.10% | 89.13% / 90.36% |

Accuracy columns are means across seeds. Contribution leads on average at all six validation budget pairs, but mixed seed-level results occur. Before fine-tuning APoZ is ahead at the Letter 60% budget for seed 7. After fine-tuning APoZ is ahead there and at the Digits 40% budget for seed 2. The post-fine-tuning mean differences (contribution minus APoZ, in pp) for digits are +0.349, +0.261, and +1.133. For letters they are +0.302, +1.365, and +1.240. All paired seed results and both cross-entropies are exported. MAC savings are theoretical and no latency was measured. [Per-seed pruning metrics and neuron IDs](initial_pruning_validation.csv) · [Paired pruning summary](initial_pruning_summary.csv)

## Reproduction and remaining scope

See the [README](../../README.md#phase-a-multiclass-extension) for retrieval and execution commands. The unmodified data archives were successfully obtained from official UCI endpoints after the restricted shell DNS lookup was blocked. The experiment ran on Python 3.11.7 and macOS arm64 with NumPy 1.26.4 and single-thread OpenBLAS 0.3.21. The capacity and pruning stages cover 18 unpruned fits and 36 compact fine-tunes. The multiseed summaries are descriptive and share the validation split used for capacity selection. The optimizer, widths, and two added classification tasks differ from Rice, so this extension does not isolate dataset difficulty from changes in training and architecture. Broader pruning baselines belong to the next phase. The final academic report remains pending.

The complete suite passed 48 tests, including the 34 Rice regressions. Central finite differences checked every weight and bias in a toy multiclass network. Other extension tests checked extreme logits, label range, split integrity, calibration scores, class-preserving compaction, and deterministic mini-batching. An independent full rerun matched the protocol, manifest, choices, curves, paired results, and all per-run CSV fields except elapsed time. SHA-256 checks verified every pre-existing project file apart from the intentionally updated README.
