"""Locations and settings of the computation (errors.py, errors_statistics.py) and the production (production.py).

What is computed and shown (datasets, ops, seeds, table and figure layout) is in args.py.
On a new machine, only the locations below need to be changed.
"""

from pathlib import Path

_HERE = Path(__file__).resolve().parent

# --- Locations -----------------------------------------------------------------------
well_base_path = ""  # contains <dataset>/data/<split>/*.hdf5
split = "test"
out_dir = _HERE / "the_well_errors"  # result files <dataset>/*.pt, snapshot fields <dataset>/*.npz
statistics_file = out_dir / "statistics.json"  # the numbers of the paper's tables and figures
pictures_dir = _HERE / "pictures"
tables_file = _HERE / "md" / "tables.tex"

# --- Model -----------------------------------------------------------------------------
model_class = "UNetConvNext"  # class in the_well.benchmark.models
model_repo = "polymathic-ai/UNetConvNext-{dataset}"  # Hugging Face repo of the pretrained model
n_steps_input = 4  # input frames the pretrained models expect

# --- Statistics ------------------------------------------------------------------------
n_permutations = 20_000  # random sign flips of the significance test (exact enumeration for <= 16 values)
statistics_seed = 0

# --- Hardware / performance ------------------------------------------------------------
device = "cuda"  # "cuda", "cuda:1", ...; falls back to the CPU (with a warning) without CUDA
tf32 = True  # TF32 matmuls/convolutions on Ampere+ GPUs (relative deviations ~1e-4 per step)
compile = True  # torch.compile the model (~1.5x faster)
max_rows = 64  # samples per model call (H200: 64 best; RTX 4070: 16). Halved on out-of-memory.
checkpoint_minutes = 10  # save unfinished results this often, so an interrupted run can resume


def snapshot_file(dataset: str) -> Path:
    """Fields of the snapshot figure of a dataset (errors.snapshots)."""
    return out_dir / dataset / "snapshots.npz"
