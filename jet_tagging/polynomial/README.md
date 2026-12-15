# Polynomial jet tagger

Run from the repository root. To plot Figure 6 without training, use the [CPU instructions](../../README.md#reproduce-the-jet-summaries-on-a-cpu). The [original measurements](figure6.csv) cover 13 sizes, 10 seeds and 8 methods. The bands are two-sided 95% Student-t intervals over seeds. At 256 training jets the mean AUC is 0.767 for the raw fit, 0.839 for Weyl and 0.846 for invariant logistic regression.

## Train from the data

Follow the [jet setup guide](../README.md#data-and-environment) through the cache step. The one-epoch check still scores the full validation and test sets.

```bash
python jet_tagging/polynomial/run.py --output results/check --sizes 256 --seeds 42 --epochs 1

# Figure 6 and all four boost windows
python jet_tagging/polynomial/run.py --output results/polynomial/main --windows
python jet_tagging/polynomial/plot.py --metrics results/polynomial/main/metrics.csv --output results/figure6_rerun.pdf

# Strict label budget and controls
python jet_tagging/polynomial/run.py --output results/polynomial/strict --strict
python jet_tagging/polynomial/run.py --output results/polynomial/controls --controls
```

Each run writes per-seed test scores to `metrics.csv` and paired AUC differences with 95% intervals to `auc.csv`. The `reference` column names the method subtracted. Intervals require two or more seeds. The run also prints the AUC of negative constituent count and records its Spearman correlation with the Weyl score.

- **Main sweep.** Seeds 42–51 use nested balanced subsets from 256 to 524,288 jets and the full 1.6 million jets. Standardization uses the full training set and selection uses all 200,000 validation jets. Omit `--windows` for Figure 6 alone. Unsuffixed boost rows use the widest window, with rapidity standard deviation and bound both 0.3.
- **Strict budget.** At each size up to 8,192, hold out every fifth jet within each class for selection and fit both scalers on the rest. The azimuthal average uses every fourth view of the 32-angle grid. Eight angles still integrate harmonics through order six exactly.
- **Controls.** Up to 8,192 jets, run the Euclidean projection, PCA, 20 random subspaces, the penalty sweep and the column-scaled logistic fit. Random-subspace metrics are averaged within each seed.

The raw model fits two logits on 815 nonconstant cubic and lower-degree monomials plus a bias. The direct fits use 17 nonconstant invariants plus an intercept. [projection.py](projection.py) averages logits by transforming the polynomial coefficients. Its 18-dimensional Weyl projection agrees with the original rational Haar-moment matrix to within `7e-18` entrywise.

Adam runs for 100 epochs with batches of 512 and keeps the first checkpoint attaining the best validation AUC. Raw training uses CUDA when available, except in the CPU strict-budget run. Pass `--device cpu` to force CPU training. Allow 2.6 GB for the main evaluation matrix plus memory for training data and temporary arrays. Fresh fits can vary with hardware and library versions.

**Figure 6(a).** The original threshold-selection script for the baseline and five post-hoc curves is unavailable. The CSV preserves its thresholds and accuracies. For these six curves, reruns choose the highest threshold maximizing correct validation decisions. Replaying the raw, azimuthal and Weyl scores changed test accuracy by at most 0.000370. Applying the recorded thresholds recovered all 390 checked accuracies. AUC and rejection are independent of this choice.
