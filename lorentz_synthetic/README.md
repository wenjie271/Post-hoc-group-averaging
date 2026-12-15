# Synthetic Lorentz regression

Section 4.8.1 and Figure 4 use six Gaussian four-vectors per example. The target is a noisy linear combination of their Minkowski inner products. The scripts generate all inputs and targets in memory from the seed of each run.

## Run

Run these commands from this directory with Python 3.11 on CPU.

```bash
python -m pip install -r ../requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python run.py --quick
```

The quick check runs all four studies with two seeds in `results_quick/`. For Figure 4 alone, run

```bash
python run.py regression
python figure4.py
```

The output is `results/figure4.pdf`. To reproduce the other results in Section 4.8.1, run

```bash
python run.py controls
python run.py anisotropy
python run.py spatial
```

Alternatively, `python run.py` runs all four studies. Pass the same `--output DIRECTORY` to the runner and plotter to change the destination.

## Read the results

Each study writes individual runs to `results/<study>_seeds.csv` and means with two-sided 95% Student-t intervals to `results/<study>.csv`. Full runs use seeds 0–19. The time and spatial standard deviations are `1 + 0.5s` and `1 − 0.3s`. The two panels use `s=0` and `s=1`.

| Study | How to read the summary |
| --- | --- |
| `regression` | Use `test_mse` for the six curves and `boost_variance` for the diagnostic with 16 common velocities on the first 1,000 test inputs. |
| `controls` | At 300 examples, compare five-fold cross-validation, the Euclidean projection and 64 random rank-22 projections per seed. The optimistic ridge reference is the smallest **mean** test MSE across the 21 numeric `ridge_<penalty>` rows. At 100 examples, `rms_from_population` measures the calibration error. |
| `anisotropy` | For each training size, sort by `sigma_ratio` and find the first pair of adjacent ratios where the Weyl mean MSE goes from below to above the baseline. |
| `spatial` | Compare the `population_risk` and `risk_law` means for each size, input law and number of views. The largest absolute difference divided by the predicted risk is about 0.34%. |

Both ridge fits use penalty 10⁻⁶. The baseline uses all 325 monomials through degree two. The invariant fit uses a constant and 21 Gram entries. The other four curves transform the baseline. At 100 examples the baseline and Weyl MSEs should be about 21.0 and 15.7 under isotropy, and 10.8 and 21.6 under anisotropy.
