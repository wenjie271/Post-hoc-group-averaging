# Compact group averaging

Section 3.3

This code evaluates the pretrained [The Well](https://polymathic-ai.org/the_well/) models
([UNetConvNext](https://huggingface.co/collections/polymathic-ai/the-well-benchmark-models)) with and without group averaging on the test split of
`active_matter`, `gray_scott_reaction_diffusion`, `rayleigh_benard` and `turbulent_radiative_layer_2D`.

## Setup

```bash
uv sync
cd src/group_averaging
```

Before anything else, set `well_base_path` in `src/group_averaging/config.py` (it is empty in the repository). It
must be an absolute path to a folder named `datasets`, which holds one subfolder per dataset:

```python
well_base_path = "/path/to/the_well/datasets/"  # contains <dataset>/data/test/*.hdf5
```

If you already have the test splits of the four datasets, point `well_base_path` at their `datasets` folder.
Otherwise download them (about 57 GB); the script writes to `well_base_path`:

```bash
uv run the_well_download.py
```

## Running

```bash
uv run compute.py      # step 1: rollouts and statistics (GPU; resumable)
uv run production.py   # step 2: figures and tables (CPU, seconds)
```

- Step 1 writes the result files, the snapshot fields and `the_well_errors/statistics.json` to `the_well_errors/`.
  Complete result files are skipped, so the shipped files make it finish at once; delete them to recompute
  everything (several GPU hours).
- Step 2 writes the six figures to `pictures/` and the two tables (without captions) to `md/tables.tex`.

## Notebook

`src/group_averaging/notebooks/pictures.ipynb` is an interactive version of step 2. It reads only the output of
step 1 (`statistics.json` and the snapshot fields), so it needs neither a GPU nor the datasets. It does no
computation of its own: each cell calls a function of `production.py`.

- **Figures:** each cell draws one of the six figures, shows it inline and saves it to `pictures/`:
  - the concentration snapshots (`active_matter`, `gray_scott_reaction_diffusion`);
  - the VRMSE of the concentration over the rollout (same datasets);
  - the VMSE against the number of averaged elements $n$ and the split of the gain (`gray_scott_reaction_diffusion`).
- **Tables:** each cell shows a table in readable form (VRMSE table; relative one-step loss asymmetry with
  $p$ values), then prints its LaTeX, which is the content of `md/tables.tex`.

Run it with the project's environment as the kernel (`uv sync` installs `ipykernel`), from the `notebooks/` folder.

## Layout

```
├── pyproject.toml, uv.lock
└── src/group_averaging/
    ├── config.py               locations, model, hardware and test settings
    ├── args.py                 what is computed and shown: rollouts, seeds, excluded trajectories, table and figure layout
    ├── funcs.py                group elements and their action on the fields
    ├── evaluation.py           data loading and group-averaged rollouts of a pretrained model
    ├── the_well_download.py    step 0: download the test splits to well_base_path
    ├── errors.py               step 1a: rollouts → result files and snapshot fields
    ├── errors_statistics.py    step 1b: result files → statistics.json (tables, tests, figure data)
    ├── compute.py              step 1: errors.py, then errors_statistics.py
    ├── production.py           step 2: figures and tables
    ├── notebooks/
    │   └── pictures.ipynb      step 2, interactively: shows and saves the figures, shows the tables
    ├── the_well_errors/        output of step 1: <dataset>/*.pt result files, <dataset>/snapshots.npz, statistics.json
    ├── pictures/               output of step 2: the six figures (.png)
    └── md/
        ├── theory.md           theory, definitions of all quantities, statistics and implementation details
        └── tables.tex          output of step 2: the two tables (LaTeX, no captions)
```
