# Chaotic relativistic dynamics


Section 4.8.2

Test-time group averaging for a Lorentz-equivariant chaotic system: the driven covariant double
well in Stueckelberg–Horwitz–Piron mechanics, in $d+1$ dimensions with symmetry group $O(d,1)$
(results for $d=1$). One network $f$ advances the state $u=(t,x,e,p,\cos\phi,\sin\phi)$ by one
step; four predictors are built from it:

| | name | predictor |
|---|---|---|
| M | Baseline | the network |
| V | Boosts | average over Gauss–Hermite boosts around the input frame |
| S | Inversions | average over the sign group $\{I,P,T,PT\}$ |
| R | Extended frame | boost to the window's rest frame, average over signs × boosts there, boost back |

Theory and method: [`docs/theory.md`](docs/theory.md).

## Pipeline

Every setting is in `src/relativistic_averaging/config.py`; its defaults reproduce the paper.
From this directory (`chaotic_relativistic_dynamics/`):

```
uv sync
uv run scripts/step1_generate.py   # config  -> data/trajectories.h5                  (~10 s)
uv run scripts/step2_compute.py    # dataset -> models/relu_mlp_cos.pt,
                                   #            results/errors.npz, results/statistics.json
uv run scripts/step3_produce.py    # results -> pictures/rollout_error.png,
                                   #            pictures/phase_portrait.png, docs/table.tex
uv run pytest                      # tests at d = 1, 2, 3
```

- **Step 1** integrates 2000 trajectories (split 1400 / 300 / 300) and reproduces
  `data/trajectories.h5` bit for bit.
- **Step 2** trains the network, chooses the averaging widths $\xi$, $\sigma$ on the validation
  split, rolls M, V, S, R out on all 300 test trajectories (to $\tau=15$) and stores the invariant
  error $d$ and the rest-frame coordinates (`errors.npz`), then tests each average against the baseline per table
  column (sign-flip permutation test, Holm-corrected; `statistics.json`). Training is
  deterministic; it reproduces the weights bit for bit on the same GPU and software setup.
- The repository ships `models/` and `results/`, so step 3 and the notebook run without steps 1
  and 2.
- **Step 3** draws the two figures and writes the table (LaTeX `tabular`, no caption). The
  error figure and the table cover $\tau\le10$ (table step 100 = right end of the figure); the
  phase portrait shows test trajectory 283, baseline and extended frame, $\tau\le15$.

`notebooks/pictures.ipynb` shows the same figures and the table (readable and as LaTeX) from
`results/`, using the same library functions, and saves them to the same files.

## Layout

```
├── src/relativistic_averaging/
│   ├── config.py       all settings and paths
│   ├── dynamics.py     equations of motion, reduced integrator, data generation, rest frame
│   ├── group.py        O(d,1): boosts, rotations, sign group, action on states
│   ├── models.py       ResidualMLP
│   ├── training.py     data loading, normalization, training, checkpoints, one-step prediction
│   ├── predictors.py   M, V, S, R and the autoregressive rollout
│   ├── errors.py       invariant distance d, choice of xi and sigma, test rollouts, errors.npz
│   ├── statistics.py   sign-flip permutation test, Holm correction, statistics.json
│   ├── figures.py      rollout-error figure, phase portrait, save_figure
│   └── tables.py       the table: data, Markdown, LaTeX
├── scripts/            step1_generate.py, step2_compute.py, step3_produce.py
├── notebooks/          pictures.ipynb
├── results/            errors.npz, statistics.json          (step 2)
├── pictures/           rollout_error.png, phase_portrait.png (step 3)
├── docs/               theory.md, table.tex                  (table: step 3)
├── models/             relu_mlp_cos.pt (+ .json)             (step 2)
├── tests/              test_pipeline.py
└── data/               trajectories.h5 (step 1, not tracked)
```

## GPU

`config.use_gpu` (default `True`) runs the network on CUDA when available and falls back to the
CPU with a warning; integrator, group action and metrics stay in float64 NumPy. torch comes from
the PyTorch `cu132` wheel index (`pyproject.toml`).
