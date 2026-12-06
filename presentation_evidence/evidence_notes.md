# DSC3001 presentation evidence

The PNGs are slide-ready renderings of repository source, captured pytest text, and checked CSV values. The research experiments were left as archived. Only the automated test suite was run.

| Image | Evidence and source | Scope |
|---|---|---|
| [code_scoring.png](code_scoring.png) | `apoz_scores` is defined at line 9 and computes the fraction of exact post-ReLU zeros at line 13. `contribution_scores` is defined at line 16 and computes mean absolute activation times the L2 norm of the outgoing weight column at line 22. The image shows lines 9–22 verbatim. [src/pruning.py](../src/pruning.py#L9) | These functions define how neurons are scored. Ranking occurs in `select_retained` at lines 25–37. The excerpt establishes no accuracy comparison. |
| [code_structural_compaction.png](code_structural_compaction.png) | `compact_network` is defined at line 40. The image shows lines 54–61 verbatim. Line 59 copies only the retained output rows and input columns of each weight matrix. Line 60 selects the corresponding bias entries. [src/pruning.py](../src/pruning.py#L40) | For a pruned hidden neuron, the same retained-index list excludes its incoming weight row and bias in its own layer and its outgoing weight column in the next layer. The function preserves the input and output dimensions at lines 46 and 55. |
| [tests_passed.png](tests_passed.png) | The terminal panel renders the captured output of the complete pytest suite. The equivalence test is `test_masked_and_compacted_match_with_successive_hidden_layers`, lines 133–148. [tests/test_pruning.py](../tests/test_pruning.py#L133) | The test uses 23 synthetic inputs across a network with three successive hidden layers. It checks finite predictions and maximum absolute error below `1e-14`. Deliberately altering the compact output bias must raise an assertion. The reference zeros removed post-ReLU activations and checks agreement using `rtol=1e-12` and `atol=1e-14`. These checks establish equivalence for the tested case. [src/pruning_checks.py](../src/pruning_checks.py#L8) |
| [compression_proof.png](compression_proof.png) | The unpruned and 60% target rows are lines 2 and 5 of the final CSV. The values were checked by recomputing both counts from the full layer widths. [results/tables/final_compression.csv](../results/tables/final_compression.csv#L2) | Both scoring methods use the same compact widths at this target. Dense MACs estimate arithmetic per example. The image contains no measured latency or accuracy. |

## Structural removal excerpt

These are lines 57–61 of [src/pruning.py](../src/pruning.py#L57).

```python
    compact = {}
    for layer, (inputs, outputs) in enumerate(zip(indices, indices[1:]), start=1):
        compact[f"W{layer}"] = params[f"W{layer}"][np.ix_(outputs, inputs)]
        compact[f"b{layer}"] = params[f"b{layer}"][outputs, :]
    return compact
```

## Captured test run

The suite exited with status 0 on macOS 27.0.1 arm64, Python 3.11.7, and pytest 7.4.0. The runtime below is the observed duration of this run.

```sh
PYTHONDONTWRITEBYTECODE=1 /opt/anaconda3/bin/python -m pytest -q -p no:cacheprovider
```

```text
EOF
cat /tmp/dsc3001-evidence/pytest.txt >> presentation_evidence/evidence_notes.md
cat >> presentation_evidence/evidence_notes.md <<'MD'
```

## Independent count check

Count one weight per adjacent input-output pair and one bias per output unit of each affine layer. For dense MACs, count one multiply-accumulate per stored weight per example, excluding separate bias additions and activation functions. [src/model.py, lines 112–122](../src/model.py#L112)

| | Unpruned | 60% target |
|---|---:|---:|
| Hidden widths | 25, 50, 50, 25 | 15, 31, 31, 16 |
| Full widths | 7 → 25 → 50 → 50 → 25 → 1 | 7 → 15 → 31 → 31 → 16 → 1 |
| Weights and dense MACs/example | 5,200 | 2,043 |
| Biases | 151 | 94 |
| Stored parameters | 5,351 | 2,137 |
| Parameter reduction | 0% | 60.063540% |
| Theoretical MAC reduction | 0% | 60.711538% |

Parameter reduction is `(5351 - 2137) / 5351`. Theoretical MAC reduction is `(5200 - 2043) / 5200`. Both percentages match the CSV when rounded to six decimal places. Checksums of all pre-existing project files matched before and after evidence generation.
