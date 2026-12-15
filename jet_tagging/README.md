# Quark–gluon jet tagging

Run these commands from the repository root in Bash. To plot Figure 6 and summarize Tables 6–7 from the saved measurements, use the [CPU commands](../README.md#reproduce-the-jet-summaries-on-a-cpu).

## Data and environment

Start with the [Python 3.11 environment](../README.md#reproduce-the-jet-summaries-on-a-cpu). Polynomial fitting and LorentzNet also need PyTorch 2.5.1. Choose the build for your hardware.

```bash
python -m pip install torch==2.5.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Download the Pythia sample without heavy quarks from the [EnergyFlow quark and gluon jets dataset](https://doi.org/10.5281/zenodo.3164691). Set `QG` to the absolute directory containing `QG_jets.npz` and `QG_jets_1.npz` through `QG_jets_19.npz`. If you need the files, EnergyFlow can download them in one call.

```bash
python -m pip install energyflow==1.3.4
python - <<'PY'
import energyflow
energyflow.qg_jets.load(num_data=2_000_000, pad=True, ncol=4,
                        generator="pythia", with_bc=False, cache_dir="datasets/qg")
PY
export QG="$PWD/datasets/qg/datasets"
```

The EnergyFlow download step loads the full sample in memory. Download the individual archives directly if memory is limited. The experiment loader reads a single archive at a time. Each archive has 100,000 jets, with quark label 1 and gluon label 0. Use numeric file order with no shuffle before splitting.

| Split | File indices | Jets |
| --- | --- | ---: |
| Training | 0–15 | 1,600,000 |
| Test | 16–17 | 200,000 |
| Validation | 18–19 | 200,000 |

[Data preparation](data.py) converts transverse momentum, rapidity, azimuth and particle ID to four-momenta in GeV. Particle ID supplies the mass. ParticleNet-Lite and LorentzNet retain the 100 particles with the largest original transverse momenta. The polynomial tagger sums over all constituents. Particle Transformer uses a different split and preprocessing described in the [averaging guide](averaging/README.md).

Build the 15 aggregate features once for the polynomial fits, distribution-shift analysis and LorentzNet subset indices.

```bash
python jet_tagging/data.py "$QG" results/cache
```

The cache holds multiplicity, the four components of total momentum, the ten upper-triangular entries of the second moment, and labels. Features are computed in double precision and saved in single precision. Scaling uses the training set. All three scripts read `results/cache` by default. Use `--cache` to change it. See the [polynomial guide](polynomial/README.md) for the strict label-budget variant, projection controls and training-size sweep.

## Distribution shift

```bash
python jet_tagging/shift.py --data "$QG"
```

Use `--seeds 42` for one repetition. The full command writes `results/shift.csv` for seeds 42–51 and prints the means. Each repetition partitions the 200,000 test jets into disjoint sources for the original and transformed samples. The classifier uses 50,000 jets per class for fitting and another 50,000 for scoring. The squared maximum mean discrepancy (MMD²) estimate uses 100,000 jets per class and a Gaussian kernel averaged over three bandwidths. A pilot of 1,024 training jets fixes the median distance. Each jet gets an independent transformation. The rest-frame test draws one of four proper sign choices per jet.

As checks, the mean classifier AUC is about 0.500 for beam rotations, 0.949 for spatial rotations and 0.844 for the widest transverse boost. The mean squared MMD for this boost is about 0.000221.

## LorentzNet without explicit particle IDs

[lorentznet.py](lorentznet.py) uses the external [LorentzNet implementation](https://github.com/wenjie271/LorentzNet-release/tree/14bbe783767a7ff73c4afc15e3e9557414088439). It constructs each graph from valid particles and passes one mask scalar per particle. Both mass treatments use the same architecture. No pretrained weights are loaded for training.

```bash
git clone https://github.com/wenjie271/LorentzNet-release.git ../LorentzNet-release
git -C ../LorentzNet-release checkout --detach 14bbe783767a7ff73c4afc15e3e9557414088439
LN=(python jet_tagging/lorentznet.py --repo ../LorentzNet-release --data "$QG")
```

The full runs are GPU-intensive. Training holds the training and validation splits in GPU memory. Each command fits one model and writes a validation-selected state dictionary and `run.json` in a distinct subdirectory of `results/lorentznet/`. For Table 7, run the four combinations for each seed.

```bash
for seed in 42 43 44; do
  "${LN[@]}" --seed "$seed"
  "${LN[@]}" --seed "$seed" --budget
  "${LN[@]}" --seed "$seed" --massless
  "${LN[@]}" --seed "$seed" --massless --budget
done
```

For the single-checkpoint boost test, use the selected seed-42 model from the full run with masses. This scores the same constituents before and after a longitudinal boost with velocity 0.6, in single and double precision. The original flip rate was about 2.3%.

```bash
"${LN[@]}" --weights results/lorentznet/massive_full_1600000_42/selected.pt --boost-check
```

For the paired comparisons below Table 7, reuse the cache from the data step. The loader selects the same nested, balanced subsets as the polynomial tagger.

```bash
for seed in {42..51}; do
  for power in {8..19}; do
    "${LN[@]}" --seed "$seed" --size "$((2 ** power))"
  done
done
```

- All fits use batches of 128, AdamW with weight decay 0.01 and the earliest maximum of validation accuracy. The 35-stage schedule repeats small subsets to reach at least 3,000 steps. Subset checks also occur after steps 1, 4, 16 and 32.
- The full recipe selects on 200,000 validation jets. Budget and subset runs use the first 20,000. The budget run uses a 15% linear warm-up followed by cosine decay and five validation checks.
- The original H200 NVL budget was 30 times a 157.8166-second ParticleNet epoch. Reserving 7.984 seconds for validation, at 3,748.18 training jets per second, gave 138,404 updates. The script fixes that step count across hardware. Training duration and inference time can vary. Table 7 reports training plus validation times for the H200 NVL runs only and seed-42 inference on 200,000 test jets, including input preparation.

## Compare the runs

The default inputs to [compare.py](compare.py) are the [ParticleNet measurements](reference/particlenet.csv), [LorentzNet measurements](reference/lorentznet.csv) and [Figure 6 data](polynomial/figure6.csv). Use the following command after the full runs to substitute newly computed results. Each option can also be used independently.

```bash
python jet_tagging/compare.py \
  --particlenet results/particlenet/per_seed.csv \
  --lorentznet results/lorentznet \
  --polynomial results/polynomial/main/metrics.csv \
  --out results/comparison_rerun
```

- `table6.csv` gives means, sample deviations and paired differences from the baseline. Multiply the AUC differences and interval endpoints by 10,000 for the table.
- `table7.csv` gives the AUC mean, sample deviation and mean rejection at 50% quark efficiency. These summaries cover predictive performance. The hardware timings are separate measurements.
- `subsets.csv` gives the LorentzNet AUC minus each polynomial reference on matching seeds, with two-sided 95% Student-t intervals. The validation gap is the highest validation AUC in the run minus the AUC at the selected step.
