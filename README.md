# Post-hoc group averaging

Code for the compact group averaging on The Well, unit-rescaling, synthetic Lorentz regression, jet-tagging and chaotic relativistic dynamics studies in *Enforcing Symmetries on Pre-trained ML Models for Physics*. The scripts are simplified versions of the research code. The jet CSVs contain the original per-seed measurements.

## Reproduce the jet summaries on a CPU

From the repository root, use Python 3.11 and Bash. This step needs no jet data or model weights.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python jet_tagging/polynomial/plot.py --output results/figure6.pdf
python jet_tagging/compare.py
```

Open `results/figure6.pdf` and `results/comparison/`. The CSVs give the performance statistics for Tables 6 and 7 and the paired subset comparisons. Check the mean AUCs against 0.899058 for ParticleNet-Lite, 0.899606 for laboratory reflections and 0.9129 for the matched-budget LorentzNet with particle masses. GPU timings are historical measurements.

## Run the experiments

The same environment can generate the data, fit the models and draw Figure 4 on a CPU.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd lorentz_synthetic && python run.py regression && python figure4.py)
```

The output is `lorentz_synthetic/results/figure4.pdf`. Follow the guides below for the other experiments. Section numbers refer to the revised manuscript.

| Guide | Paper results | Additional requirements |
| --- | --- | --- |
| [Compact group averaging](compact_group_averaging/README.md) | §3.3, six figures and two tables on The Well | Separate uv environment (Python 3.14). The shipped results reproduce the figures and tables; recomputing them needs the test splits (about 57 GB) and a GPU |
| [Unit rescaling](unit_rescaling_group/README.md) | §4.6.2, Tables 4 and 11–15 | Separate Python 3.14 environment |
| [Synthetic Lorentz regression](lorentz_synthetic/README.md) | §4.8.1, Figure 4 and controls | None |
| [Chaotic relativistic dynamics](chaotic_relativistic_dynamics/README.md) | §4.8.2, rollout-error figure, phase portrait and rollout table | Separate uv environment (Python 3.14, PyTorch). The shipped results reproduce the figures and the table; the full pipeline (data, training, evaluation) takes about 2 minutes on a GPU |
| [Jet data and LorentzNet](jet_tagging/README.md) | §4.8.3, Table 7, subset comparisons and distribution shift | EnergyFlow jets, external LorentzNet for training |
| [Polynomial tagger](jet_tagging/polynomial/README.md) | Figure 6 and Appendix B.3 | Jet data and PyTorch for fitting. See the guide for the original validation thresholds. |
| [Neural network averages](jet_tagging/averaging/README.md) | Table 6 and the Particle Transformer check | External models, compatible weights and jet data |

For ParticleNet-Lite and the Particle Transformer this repository provides the post-hoc evaluation code only.

`compact_group_averaging/` and `chaotic_relativistic_dynamics/` are self-contained [uv](https://docs.astral.sh/uv/) projects with their own environment: run `uv sync` inside the folder and follow its guide. They do not use `requirements.txt`.
