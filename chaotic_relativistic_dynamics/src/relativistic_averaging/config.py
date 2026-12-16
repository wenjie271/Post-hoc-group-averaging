"""Every setting of the pipeline: paths, physics, data, training, evaluation, figures.

The defaults reproduce the paper's results; the three scripts take no arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = _ROOT / "data" / "trajectories.h5"      # step 1 writes it, step 2 reads it
MODEL_DIR = _ROOT / "models"
MODEL_PATH = MODEL_DIR / "relu_mlp_cos.pt"          # step 2 trains it
RESULTS_DIR = _ROOT / "results"
ERRORS_PATH = RESULTS_DIR / "errors.npz"            # step 2: errors of every predictor
STATISTICS_PATH = RESULTS_DIR / "statistics.json"   # step 2: significance tests
PICTURE_DIR = _ROOT / "pictures"                    # step 3: figures (png)
TABLE_PATH = _ROOT / "docs" / "table.tex"           # step 3: the table (LaTeX tabular)

use_gpu: bool = True
# Run the torch networks (training and inference) on CUDA when available. Only the networks
# move: the integrator, the group action and every metric stay in float64 numpy on the CPU.
# Checkpoints are written with CPU tensors, so they load on a machine without a GPU.


def torch_device():
    """CUDA if use_gpu and available, else CPU (with a warning if a GPU was requested).

    torch is imported lazily so that the physics modules do not pull it in.
    """
    import torch
    if use_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if use_gpu:
        import warnings
        warnings.warn("config.use_gpu is set but CUDA is not available; using the CPU",
                      RuntimeWarning, stacklevel=2)
    return torch.device("cpu")


@dataclass(frozen=True)
class Params:
    """Physics of the driven covariant double well.

    Generator: K = P.P/2M - (lam/4)(X.X + b^2)^2 + kap*(X.X)*cos(Omega*tau). The minus sign on
    the quartic term is deliberate: P.P is indefinite, so in the timelike region the effective
    potential is -V, and the opposite sign gives an inverted well in which every orbit diverges.
    """

    M: float = 1.0
    b: float = 1.0
    lam: float = 1.0
    kap: float = 0.3
    Omega: float = 1.0
    dtau: float = 0.005          # integration step


@dataclass(frozen=True)
class Config:
    """Initial-condition prior, integration cadence and dataset splits."""

    D: int = 1                   # spatial dimensions; the group is O(D,1)
    s: float = 0.5               # Rayleigh scale of the mass m0
    xi: float = 0.8              # Gaussian scale of the rapidity chi0
    chi0_cap: float = 4.0        # reject |chi0| above this
    tau_burn: float = 30.0       # discarded before recording
    T_record: float = 150.0      # recorded span per trajectory
    dtau_sample: float = 0.1     # sampling interval = one model step
    renorm_every: int = 200      # tangent renormalisation period (integration steps), FTLE
    delta0: float = 1e-9         # initial tangent norm, FTLE
    ftle_threshold: float = 0.02  # regular iff Lambda_T < threshold
    split_fractions: tuple[float, float, float] = (0.70, 0.15, 0.15)
    n_trajectories: int = 2000   # train / val / test = 1400 / 300 / 300
    seed: int = 666


@dataclass(frozen=True)
class TrainConfig:
    """The network and its training recipe (training.train_model)."""

    k: int = 8                   # window length
    hidden_sizes: tuple[int, ...] = (128, 128, 128)
    activation: str = "relu"
    epochs: int = 100
    batch_size: int = 1024
    lr: float = 2e-3             # peak learning rate
    schedule: str = "cosine"     # linear warm-up, cosine decay to 0
    warmup_steps: int = 1000
    weight_decay: float = 0.0
    seed: int = 666


@dataclass(frozen=True)
class EvalConfig:
    """Test-time predictors, rollouts, table columns and significance tests."""

    xi_grid: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5)    # boost-average width, chosen on val
    sigma_grid: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6)      # rest-frame smoothing, chosen on val
    n_select: int = 75           # rollout steps scored on val for the choice
    n_boost: int = 8             # Gauss-Hermite nodes of V (per axis)
    n_rest: int = 4              # Gauss-Hermite nodes of R (per axis)
    tau_max: float = 10.0        # error figure and table: tau in [0, tau_max] (step 100 = tau 10)
    tau_rollout: float = 15.0    # stored test rollouts (>= tau_max; the phase portrait goes to 15)
    steps: tuple[int, ...] = (1, 10, 100)   # table columns: error after these steps
    n_rollout: int = 15          # table column "Rollout": sum of the errors over steps 1..n
    n_perm: int = 20000          # random sign patterns of the permutation test
    perm_seed: int = 0


@dataclass(frozen=True)
class FigureConfig:
    """Production figures."""

    example_index: int = 283     # test trajectory of the phase portrait
    example_predictors: str = "MR"   # predictors drawn in it, any of "MVSR"
    example_tau_max: float = 15.0    # its horizon (<= EvalConfig.tau_rollout)
    font: int = 16               # axis labels
    font_small: int = 14         # ticks, legend
    dpi: int = 200


# Predictors: key -> label in the figures and the table
PREDICTORS = {"M": "Baseline", "V": "Boosts", "S": "Inversions", "R": "Extended frame"}


def stride(params: Params, cfg: Config) -> int:
    """Integration steps per recorded sample. Raises if dtau_sample is not a multiple of dtau."""
    st = round(cfg.dtau_sample / params.dtau)
    if abs(st * params.dtau - cfg.dtau_sample) > 1e-12:
        raise ValueError(f"dtau_sample={cfg.dtau_sample} is not a multiple of dtau={params.dtau}")
    return int(st)


def n_samples(params: Params, cfg: Config) -> int:
    """Recorded samples per trajectory."""
    return int(round(cfg.T_record / cfg.dtau_sample))


# Layouts for D spatial dimensions:
#   S = (t, xvec, e, pvec, phi)               width 2D+3  (integrator state)
#   u = (t, xvec, e, pvec, cos_phi, sin_phi)  width 2D+4  (stored, model-facing)
#   (X, P)                                    width 2D+2  (the two Lorentz vectors)

def state_width(D: int) -> int:
    return 2 * D + 3


def encoded_width(D: int) -> int:
    return 2 * D + 4


def vector_width(D: int) -> int:
    return 2 * D + 2


def spatial_dim_from_encoded(width: int) -> int:
    """D from a u-layout width (2D+4)."""
    if width < 6 or width % 2:
        raise ValueError(f"not a u-layout width: {width}")
    return (width - 4) // 2


def spatial_dim_from_state(width: int) -> int:
    """D from an S-layout width (2D+3)."""
    if width < 5 or width % 2 == 0:
        raise ValueError(f"not an S-layout width: {width}")
    return (width - 3) // 2


def spatial_dim_from_width(width: int) -> int:
    """D from an S (odd) or u (even) width. A bare (X, P) pair (2D+2) reads as a lower-D u,
    except at width 4; callers holding one at D >= 2 must pass D explicitly."""
    if width == 4:
        return 1
    return spatial_dim_from_state(width) if width % 2 else spatial_dim_from_encoded(width)
