# Unpruned Rice baseline audit

The professor’s notebook is a NumPy teaching implementation using UCI Rice. Hu et al. evaluated network trimming on LeNet and VGG-16. Their procedure removes connections to and from selected neurons, then retrains with surviving pretrained weights, iterating this process. The paper also describes a per-layer mean-plus-one-standard-deviation APoZ threshold. [Hu et al. (2016), §§3–4](https://arxiv.org/abs/1607.03250)

## Data and preprocessing

The notebook decodes a Base64/gzip payload, parses its ARFF with SciPy, and forms the float64 feature matrix in ARFF column order. The seven features are Area, Perimeter, Major_Axis_Length, Minor_Axis_Length, Eccentricity, Convex_Area, and Extent. All feature values are finite. The raw feature and label shapes are `(3810, 7)` and `(3810,)`. Cammeo maps to 0 and Osmancik to 1.

| Partition | Rows | Cammeo (0) | Osmancik (1) |
|---|---:|---:|---:|
| Full dataset | 3,810 | 1,630 | 2,180 |
| Original training | 3,048 | 1,304 | 1,744 |
| Original held-out test | 762 | 326 | 436 |
| Future fit | 2,438 | 1,043 | 1,395 |
| Future validation | 610 | 261 | 349 |

The original split is 80/20, stratified by class with `random_state=42`. The scaler learns the population mean and standard deviation of each feature from the 3,048 training rows and applies those statistics to test features. The reproduced arrays match the originals element for element. Before forward propagation, features and labels become `(7, 3048)` and `(1, 3048)` for training and `(7, 762)` and `(1, 762)` for test. Each column is one example.

## Model and training

The dense architecture is 7–25–50–50–25–1. The four hidden layers use ReLU and the output uses sigmoid. Each layer computes `Z = W @ A_prev + b`, with one bias per output unit broadcast across examples. Forward propagation caches the input activation and pre-activation of each layer for backpropagation. For a batch of `n` examples, a layer with `d` outputs has a `(d, n)` activation matrix.

| Layer | Weight shape | Bias shape | Weights | Biases |
|---|---|---|---:|---:|
| 1 | `(25, 7)` | `(25, 1)` | 175 | 25 |
| 2 | `(50, 25)` | `(50, 1)` | 1,250 | 50 |
| 3 | `(50, 50)` | `(50, 1)` | 2,500 | 50 |
| 4 | `(25, 50)` | `(25, 1)` | 1,250 | 25 |
| 5 | `(1, 25)` | `(1, 1)` | 25 | 1 |

The original initializer defaults to seed 99, but the training function explicitly passes seed 2. It samples both weights and biases from a standard normal distribution scaled by 0.1, drawing weights before biases within each layer. The reusable implementation uses a local legacy NumPy `RandomState(2)`. Its initial arrays match the original seed-2 arrays exactly.

The training loop makes 1,000 full-batch gradient-descent updates at learning rate 0.01. Each epoch performs a forward pass, computes mean binary cross-entropy and, in the original, accuracy before the update, then backpropagates through the sigmoid and ReLUs. It averages weight and bias gradients over examples and subtracts learning rate times gradient. The loop uses the same training rows each epoch, with no minibatching, early stopping, or validation. The plot shows pre-update training loss at each epoch. The reported test results use parameters after the final update.

## Teaching reproduction

| Metric | Value |
|---|---:|
| Test accuracy | 0.9068241469816273 (691/762) |
| Test mean binary cross-entropy | 0.33429314196894794 |
| Parameters including biases | 5,351 |
| Weights excluding biases | 5,200 |
| Biases | 151 |
| Parameter memory | 42,808 bytes |
| Estimated dense multiply-adds per example | 5,200 |

The accuracy rule predicts class 1 when the sigmoid probability is strictly greater than 0.5. Loss uses natural logarithms and averages the notebook’s unclipped binary cross-entropy over all 762 test examples. The weight count is the sum of input width times output width for each layer. The bias count is the sum of output widths. Memory is the sum of weight and bias array payloads, 5,351 float64 scalars × 8 bytes. It excludes array metadata, intermediates, scaler state, and optimizer state. The dense operation estimate counts one multiply-accumulate per weight for each example. It excludes separate bias additions, activations, and preprocessing.

## Original APoZ and evaluation

`prune_activation_zeros` makes a forward pass over the standardized training examples, reapplies ReLU to each cached hidden pre-activation, then averages exact zeros across examples for each neuron. It ranks all hidden neurons together by descending APoZ. Ties preserve layer and neuron order. Each selected neuron has its incoming weight row, bias, and next layer’s outgoing weight column set to zero. The output neuron and at least one neuron per hidden layer are retained. Selection stops once the rounded target count of zero weight entries is reached or eligible candidates are exhausted. Whole-neuron groups can overshoot the target. The zero count includes already-zero entries and excludes biases.

The final teaching comparison sets a nominal 70% weight sparsity, builds five variants from the trained baseline using training data where scoring or reconstruction needs it, and reports accuracy and zero-weight fraction on the same held-out test set. It uses no validation set and performs no post-pruning fine-tuning. Reconstruction refits layers as part of its pruning procedure. APoZ keeps all weight and bias array shapes, so its zero fraction leaves dense storage and the dense multiply-add estimate unchanged.

## Step 2 evaluation protocol

The experimental notebook uses the existing stratified partitions with seed 42 for both split stages. It fits the scaler and trains one common MLP on 2,438 fit rows, with the same seed-2 initialization and 1,000 full-batch updates at learning rate 0.01. Fit rows also serve as the calibration and compaction verification set. The 610 validation rows are transformed with the fit scaler and used only to report the unpruned model’s metrics. The original 762 test rows are reserved for final reporting after Step 3 settings are fixed.

## Scoring and physical compaction

For each hidden layer, the following layer’s cached input is the post-ReLU activation matrix from the same forward pass. Rows are neurons and columns are calibration examples. APoZ is `mean(a_j == 0)` over examples and removes the highest values first. The contribution score is `mean(abs(a_j)) * norm(W_next[:, j], 2)` and removes the lowest values first. Within a layer, exact ties remove the smaller original neuron index first.

The forward pass is `Z_next = W_next @ A + b_next`, so neuron `j` contributes `W_next[:, j] * a_j` to the next layer’s preactivation. Removing only that neuron, with other current-layer activations fixed, changes the preactivation by the negative of this vector. Its mean L2 norm over fit samples equals the contribution score and serves as a proxy for broader downstream importance. It does not model joint removals, which can reinforce or cancel each other, or guarantee final accuracy.

Scores are computed once on the common unpruned baseline. Both rankings use the same number of removals per hidden layer. The compact network indexes each weight matrix by original retained output rows and retained input columns, and indexes each bias by the retained output rows. Input features, output dimensions, and output bias are preserved. The reference used for verification keeps the full matrices and zeros removed neurons after every hidden ReLU, so removed activations cannot contribute to subsequent layers.

## Matched budget allocation

For every feasible total number of hidden neurons removed, calculate the ideal per-layer quota as that total times the layer’s original width divided by 150. Start at the floor of each quota, with a cap that retains at least one neuron per layer. Assign leftover removals to the largest remaining quota shortfall, breaking ties by earlier layer. Select the common plan closest to each target in total parameters, breaking exact budget ties by fewer neurons removed.

For widths from input through output, weights are the sum of adjacent-width products and biases are the sum of output widths across layers. Dense MACs per example equal the weight count. Memory is 8 bytes per stored float64 scalar and excludes array metadata and temporaries. Since adjacent layer widths are multiplied and whole neurons are removed, reachable budgets are discrete.

| Target | Actual | Deviation (pp) | Hidden widths | Removed per layer | Parameters | MACs/example |
|---:|---:|---:|---|---|---:|---:|
| 20% | 20.612970% | +0.612970 | 22, 44, 45, 22 | 3, 6, 5, 3 | 4,248 | 4,114 |
| 40% | 39.955149% | −0.044851 | 19, 38, 39, 19 | 6, 12, 11, 6 | 3,213 | 3,097 |
| 60% | 60.063540% | +0.063540 | 15, 31, 31, 16 | 10, 19, 19, 9 | 2,137 | 2,043 |

The 20% target has the largest deviation. Under this allocation, the closest plan removes 1,103 parameters. Its nearest lower-reduction neighbor removes 1,035 parameters (19.342179%).

## Step 2 sanity-check results

| Unpruned model partition | Correct | Accuracy | Mean binary cross-entropy |
|---|---:|---:|---:|
| Fit | 2,272 / 2,438 | 0.9319114027891715 | 0.3131023581985011 |
| Validation | 571 / 610 | 0.9360655737704918 | 0.31156196729825947 |

The toy APoZ scores are `[0.5, 0, 0.5]` for activation rows `[0, 2]`, `[1, 3]`, and `[2, 0]`. With outgoing column norms `[5, 2, 17]`, the contribution scores are `[5, 4, 17]`. All 150 scores from each method on Rice are finite. Hidden layers 1 through 4 have 0, 8, 5, and 5 zero contribution scores, respectively, matching the counts of neurons with APoZ equal to 1 in this run.

For both methods at all three budgets, the maximum and mean absolute differences between masked and compact probabilities were exactly 0 across 2,438 fit examples. The check uses float64 with relative tolerance `1e-12` and absolute tolerance `1e-14` for portability. Removing zero neurons preserved probabilities bit for bit. All 19 new pruning tests and all 5 historical baseline tests passed.

On this seed, both rankings select identical neuron sets at the 20% and 40% targets. At 60%, contribution replaces three APoZ selections in hidden layer 1 and one in layer 3. This limits what a comparison at a single seed can establish at the lower budgets. [Score summaries](results/tables/pruning_score_summaries.json) · [Plans and retained indices](results/tables/pruning_plans.json)

## Reproducibility

Follow the [README commands](README.md) to run the experimental notebook and tests. The archived Step 1 run used Python 3.11.7 on macOS arm64, NumPy 1.26.4, SciPy 1.11.4, scikit-learn 1.4.2, and one BLAS thread. Original and refactored Step 1 runs matched exactly on split inputs, initial and trained parameters, test probabilities, and test loss. The Step 2 sandbox denied Jupyter kernel socket binds, so the notebook’s exported Python cells ran headlessly. The original notebook’s SHA-256 before and after was `85d380b768bcf178f402846fc34ee42a320ebd1a84c18613cf755ab483f98269`.

For Step 3, fix the seed and fine-tuning protocol before any final held-out test evaluation. Step 2 runs no fine-tuning and measures no pruned-model accuracy.

## Step 3 controlled validation experiment

The three training seeds are 2, 7, and 11. Each seed has one 1,000-epoch unpruned checkpoint, trained on the fixed 2,438-row fit partition. APoZ and contribution score that checkpoint on the same fit data and prune once using the three Step 2 plans. The two ablations rank by mean absolute activation or outgoing L2 norm alone. Both prefer smaller values and use the same tie-break. This comparison uses a single pruning stage followed by one fine-tune stage. Hu et al. repeatedly pruned and retrained.

Each compact model starts from its inherited parameters and takes exactly 200 fit-only full-batch gradient steps at learning rate 0.01. Baseline and fine-tuning share the same backward pass and parameter update. Nonuniform compact shapes were tested against central finite differences. All 36 compact runs completed with finite losses and predictions. The recorded curves show fit BCE before each update. Validation metrics are computed immediately after pruning and after the 200th update, with no early stopping or validation-selected checkpoint. The 762 held-out test samples were never scored. The historical baseline regression now tests live deterministic predictions on fit/validation and reads the archived test count from its Step 1 JSON.

| Seed | Unpruned validation correct | Validation accuracy | Validation BCE |
|---:|---:|---:|---:|
| 2 | 571/610 | 93.60655738% | 0.31156196729825947 |
| 7 | 565/610 | 92.62295082% | 0.36998004961460323 |
| 11 | 569/610 | 93.27868852% | 0.27741250946361484 |

### Paired validation results

The paired difference is contribution accuracy minus APoZ accuracy for the same seed and budget. Aggregate means are unweighted across seeds and SD is the sample standard deviation. Percentage-point differences use exact correct-count differences before scaling by the common validation size.

| Target | Before fine-tuning, mean ± SD (pp) | After fine-tuning, mean ± SD (pp) |
|---:|---:|---:|
| 20% | −0.164 ± 0.284 | 0.000 ± 0.000 |
| 40% | −0.109 ± 0.501 | 0.000 ± 0.000 |
| 60% | 0.000 ± 0.591 | +0.164 ± 0.434 |

After fine-tuning the 60% target, contribution correctly classified four more validation examples than APoZ at seed 2 and one fewer at seed 7. Seed 11 tied. The three-seed mean gain is equivalent to one additional correct prediction per seed on a split of 610. At lower budgets, every seed tied in post-fine-tuning accuracy, although different selections sometimes yielded different probabilities. Contribution had lower mean validation BCE than APoZ at every budget and both stages. The largest difference was before fine-tuning at the 60% target, with mean BCE 0.323712 versus 0.379285 and equal mean accuracy.

Neither single-factor ablation nor the product led on mean accuracy across every budget and stage. After fine-tuning at the 60% target, the product reached 93.2240%, both single-factor scores reached 93.1694%, and APoZ reached 93.0601%. The differences are descriptive. All three seeds use one dataset and the same validation split, and the observed gains and losses involve a few examples. MAC estimates describe dense arithmetic. CPU latency was not measured.

### Selection overlap and APoZ ties

A replacement counts one removed ID exchanged for a different ID between methods. The symmetric difference counts both IDs, and Jaccard similarity is intersection divided by union. The complete layerwise data and original IDs are in the [overlap CSV](results/tables/selection_overlap.csv).

| Seed | Replacements by layer at 20% | At 40% | At 60% |
|---:|---|---|---|
| 2 | 0, 0, 0, 0 | 0, 0, 0, 0 | 3, 0, 1, 0 |
| 7 | 1, 0, 0, 0 | 3, 1, 0, 0 | 5, 0, 1, 0 |
| 11 | 1, 0, 0, 0 | 2, 1, 0, 0 | 4, 2, 2, 0 |

At seed 2 and the two lower budgets, both selections and validation probabilities are exactly identical before and after fine-tuning. Across the nine pairs, layer 4 always agrees and layer 1 accounts for 19 of 27 replacements. Exact APoZ ties involve 26, 34, and 31 of 150 hidden neurons for seeds 2, 7, and 11. Seven of 36 layer cutoffs split an APoZ tie. With contribution’s selections fixed, allowing any valid APoZ cutoff tie-break eliminates zero of the 27 replacements. This separates exact APoZ tie ambiguity from ranking disagreements. The local score and these disagreements alone cannot establish an accuracy gain.

### Verification and final evaluation

Run `MPLBACKEND=Agg python -m src.experiments` and `python -m pytest -q` from the project root. The sandbox denied socket binding for the Jupyter kernel. The Python runner produced the tables and figures, and the exported notebook presentation cells loaded the resulting artifacts successfully. The detailed model results, overlap rows, and curve CSVs reproduced byte for byte on a second run. Step 1 and Step 2 artifacts and the professor’s notebook retained their original checksums.

The outputs are ready for presentation as validation results. The held-out evaluation can proceed after the final analysis, reporting rules, and model comparisons are locked.
