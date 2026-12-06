# Member 3 — Five findings for the results slides

1. **Both methods cut model size by the same amount.** At the strongest budget, they reduce the model from **5,351 to 2,137 parameters** (−**60.063540%**) and from **5,200 to 2,043 theoretical MACs/example** (−**60.711538%**). Put the parameter/MAC table from `results/tables/final_compression.csv` on the setup slide. Label MACs as an arithmetic estimate.

2. **TEST accuracy was essentially tied at the two lower budgets.** After fine-tuning, contribution averaged **+0.044 percentage points** over APoZ at both **20.612970%** and **39.955149%** parameter reduction. On the main results slide, use `test_accuracy_after_fine_tune.png`. The two averages differed by the equivalent of one extra correct prediction across the three seed runs at each lower budget.

3. **At the highest budget, all three TEST runs favored APoZ after fine-tuning.** Contribution was **−0.306 ± 0.076 percentage points** behind, with **2, 2, and 3 fewer correct predictions** out of 762. Put `test_paired_differences.png` on the seed-level results slide. Its error bars are sample SD across three seeds. The two panels show before and after fine-tuning.

4. **The small VALIDATION advantage reversed on TEST.** At the highest budget the post-fine-tuning difference was **+0.164 ± 0.434 pp on VALIDATION** and **−0.306 ± 0.076 pp on TEST**. Use `validation_vs_test_paired_differences.png` on the interpretation slide. These measurements support a cautious conclusion from one dataset, one architecture, and three seeds.

5. **Different scores sometimes picked the same neurons.** At seed 2, the two lower budgets produced identical selections and identical TEST probabilities. Across the nine seed-budget pairs, there were **27 exchanges**, including **19 in the first layer**. None of the exchanges could be removed by changing only the exact APoZ cutoff tie-break. Use `selection_overlap.png` on an optional mechanism or Q&A slide. Label it **FIT calibration** and explain that selection overlap describes which neurons were removed.

The closing message is that **both methods achieved real compression. The contribution score did not consistently improve accuracy, and APoZ performed better at the strongest budget on the locked TEST split.** [Figure folder](results/figures) · [Full findings](results/final_findings.md)
