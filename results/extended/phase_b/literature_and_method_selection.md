# Literature and method selection

## Why Network Trimming and APoZ

Hu, Peng, Tai, and Tang’s *Network Trimming* was selected because it directly studies the removal of inactive neurons using ReLU activation statistics. Its Average Percentage of Zeros (APoZ) gives the fraction of samples on which a neuron is inactive. That is a useful, interpretable reference for our specific question about whether activation magnitude and outgoing weights carry information beyond how often a neuron fires. Hu et al. repeatedly removed neurons and retrained. This study isolates a single pruning decision at fixed per-layer quotas, followed by a shared fine-tuning schedule. [Hu et al., 2016](https://arxiv.org/abs/1607.03250)

APoZ treats every nonzero activation alike. Our contribution score multiplies mean absolute activation by the L2 norm of the outgoing weight column. For a single removed neuron, this equals the mean L2 norm of its direct contribution to the next affine layer’s preactivation. It explains the quantity being approximated, while leaving downstream nonlinearities, substitutable neurons, and the task loss outside the score.

## Why these comparators

| Method | Hidden-neuron ranking | Scientific role |
|---|---|---|
| APoZ | Remove highest mean exact-zero indicator over fit activations | Data-driven baseline anchored in the primary paper |
| Contribution-aware | Remove lowest `mean_i(abs(a_ji)) × L2(W_next[:, j])` | Tests the value of activation scale and outgoing connectivity |
| Random structured | Remove the first IDs under a uniform random ranking within each layer | Measures what the fixed compact architecture and fine-tuning can recover from uninformed selection |
| Incoming-weight neuron norm | Remove lowest `L2(W_current[j, :])`; exclude bias | Weight-only structured baseline, with no data or gradient pass |
| First-order Taylor-inspired | Remove lowest `mean_i(abs(a_ji × ∂CE_i/∂a_ji))` | Estimates task-loss sensitivity using fit labels and gradients |

Random pruning uses five masks per initialization and budget to capture selection variability. The incoming norm groups one full row per neuron because this code stores affine weights as `(outputs, inputs)`. It does not rank individual weights. Taylor pruning has precedent in importance estimation based on expansions of task loss. Our implementation uses absolute per-example products averaged once over fit rows, independent of gradient sign cancellation. It uses one-shot selection and a fixed per-layer budget. The paper also investigates different estimators and iterative removal, so our result describes this specific Taylor-inspired comparator. [Molchanov et al., CVPR 2019](https://arxiv.org/abs/1906.10771)

## Published methods reviewed outside this implementation

- **Network Slimming** learns sparsity in convolutional channel scales, reusing batch-normalization scale parameters. The present MLPs have no batch normalization. Applying that procedure would require a different architecture or sparsity-aware training, changing how the shared checkpoints were produced. [Liu et al., ICCV 2017](https://arxiv.org/abs/1708.06519)
- **LAMP** uses a rescaled individual-weight magnitude score for global pruning and layerwise sparsity allocation. Here, pruning removes whole neurons and its layerwise allocations are fixed. LAMP-style weight sparsity cannot be read directly as a smaller dense architecture. [Lee et al., ICLR 2021](https://arxiv.org/abs/2010.07611)

## What matched dimensions establish

At any dataset and budget, each method inherits the same unpruned checkpoint within a seed and produces the same widths. Compaction removes the selected rows, associated biases, and outgoing columns, retaining every output class. Parameter and MAC counts are therefore equal across methods. The initial comparison isolates the choice of retained neurons, and the post-fine-tuning comparison also measures their recovery under the same update schedule.

The comparison uses only two multiclass datasets, fixed proportional quotas, a single fine-tuning schedule, and three initializations. The five random masks within each initialization are dependent through their shared checkpoint. Held-out data remain reserved. Timing measures score generation only. The dense MAC count describes theoretical inference work and no actual inference latency was measured. See the [Phase B experimental audit](phase_b_experimental_audit.md) for the outcomes.
