# Unit rescaling

Section 4.6.2 and Appendix C compare projections and frame averages for force regression and Reynolds-number classification. Both datasets are generated locally.

## Run

From this directory, use a separate Python 3.14 environment on CPU. The paper used Python 3.14.5.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python run.py compare-methods --quick
python additional.py frames --quick
```

Run the studies you need. Each command uses seeds 0–9 and writes to `results/<study>/`.

```bash
python run.py compare-methods
python run.py check-projection
python run.py vary-size
python additional.py frames
python additional.py shift
python additional.py controls
python additional.py calibration
```

All commands accept `--quick` for a reduced test in `results/<study>_quick/`, `--seeds N` to change the number of runs and `--output DIRECTORY` to choose the output folder. Calibration uses a 100,000 by 260 design matrix plus temporary arrays.

## Match the paper

Open `summary.csv` in each output folder. The first three commands also write `rows.csv` with the individual evaluations.

| Result | Study | Rows to use |
| --- | --- | --- |
| Table 4 | `compare-methods` and `frames` | Use all five methods in `compare-methods`. Add `range_weighted` and `least_squares` from `frames` with `metric=error`. |
| Table 11 | `check-projection` | Deterministic grid and paired Monte Carlo with 32, 128 and 256 evaluations. Use the mean and maximum relative errors. |
| Table 12 | `vary-size` | `non_invariant_features=500`, `train_size` of 50 or 3000. |
| Table 13 | `vary-size` | `train_size=3000`, `non_invariant_features` of 25 or 250. |
| Table 14 | `frames` | Fixed-unit regression at shift 0. Use `error` and `in_range`, and the baseline from `compare-methods`. |
| Table 15 | `shift` | Fixed-unit training at shifts 0, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2 and 3. |
| Appendix C, coefficient controls | `controls` | Read the pooled median for `random_mask`, the mean for `magnitude_mask`, and the smallest mean error across `penalty_*` rows. The `beats_weyl` mean is the fraction of masks that outperform the same seed's projection. |
| Appendix C, calibration | `calibration` | Read `relative_distance` against the 100,000-input fit. `rates.csv` reports the negative slope of log mean distance against log sample size through 30,000 inputs. |

The unit factors have log₁₀ half-widths 0 (`fixed_units`), 1 (`small_unit_shifts`) or 2 (`large_unit_shifts`). Training uses the first two laws. Each test shift uses an independent physical sample, so even equivariant predictors can have slightly different errors across columns.

The scripts average NRMSE or Bernoulli KL over 16 unit systems per nonzero shift, then report the mean and sample standard deviation across seeds. Classification averages logits before applying the sigmoid. The random-mask study draws 200 masks per seed.

For fixed-unit force regression at shift 0, the mean NRMSE should be about 0.0142 for the baseline, 0.120 for Weyl projection, 0.0210 for the range-weighted frame and 0.0258 for least-squares canonicalization. Large shifts can amplify floating-point and solver differences.
