"""Symmetry transforms of The Well's fields, group operations, and dataset statistics.

Fields are channel-last tensors (..., X, Y, F). The channel order comes from the dataset's
metadata: scalars, then vector components, then rank-2 tensor components, e.g.
    [pressure, velocity_x, velocity_y, D_xx, D_xy, D_yx, D_yy]

    FieldLayout          how rotations and reflections act on the channels
    Op                   an averaging operation from args.py, e.g. Op("d4") or Op("s1", n=4, ax=0)
    G                    one group element: rotate, then flip, then shift
    group_elements       Op -> [G, ...] (all elements of a finite group, or n random shifts)
    transform, inverse   apply a group element to fields, and undo it
    symmetry_violations  why an Op does not map the domain's boundary conditions onto themselves
    get_stats            per-channel mean and std from stats.yaml
"""

import os
from collections import namedtuple
from dataclasses import dataclass

import numpy as np
import torch
import yaml

from config import well_base_path

SPATIAL_DIMS = (-3, -2)  # (x, y) dims of a channel-last field tensor
BC_NAMES = {0: "WALL", 1: "OPEN", 2: "PERIODIC"}  # codes of the_well's BoundaryCondition


# --------------------------------------------------------------------------------------
# Field transforms
# --------------------------------------------------------------------------------------


class FieldLayout:
    """Channels of a dataset's fields and how rotations and reflections act on them.

    A tensor component transforms as T'_ab = R_ai R_bj T_ij. For a 90° rotation (x -> y, y -> -x),
    component c takes the value of component swap(c) (letters x <-> y exchanged) times
    (-1)^(number of x in c):  v_x' = -v_y,  v_y' = v_x,  D_xy' = -D_yx,  D_xx' = D_yy.
    A reflection of axis a multiplies component c by (-1)^(number of a in c):  v_x' = -v_x.
    """

    def __init__(self, field_names: dict, device):
        """field_names: {rank: [names]} of WellMetadata, e.g. {0: ["p"], 1: ["velocity_x", "velocity_y"]}."""
        # One (field, component) per channel, e.g. ("velocity", "x"); component "" for scalars.
        self.channels = []
        for rank in sorted(field_names):
            for name in field_names[rank]:
                if rank == 0:
                    self.channels.append((name, ""))
                else:
                    field, component = name.rsplit("_", 1)
                    self.channels.append((field, component))
        self.n_channels = len(self.channels)
        self.field_names = list(dict.fromkeys(field for field, _ in self.channels))  # keys of stats.yaml

        swap = str.maketrans("xy", "yx")
        self.rot_source = torch.tensor(
            [self.channels.index((f, c.translate(swap))) for f, c in self.channels], dtype=torch.long, device=device
        )
        self.rot_sign = torch.tensor([(-1.0) ** c.count("x") for _, c in self.channels], device=device)
        self.flip_sign = torch.tensor([[(-1.0) ** c.count(a) for _, c in self.channels] for a in "xy"], device=device)

    def rot(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """Fields x (..., X, Y, F) rotated by k * 90° (from x towards y)."""
        for _ in range(k % 4):
            x = x[..., self.rot_source] * self.rot_sign
        return torch.rot90(x, k, SPATIAL_DIMS)

    def flip(self, x: torch.Tensor, ax: int) -> torch.Tensor:
        """Fields x (..., X, Y, F) reflected along axis ax (0 = x, 1 = y)."""
        return torch.flip(x, [SPATIAL_DIMS[ax]]) * self.flip_sign[ax]


# --------------------------------------------------------------------------------------
# Group operations
# --------------------------------------------------------------------------------------

FINITE_GROUPS = ("none", "d1", "d4")  # averaged over all elements
SHIFT_GROUPS = ("s1", "t2")  # averaged over n random elements


@dataclass(frozen=True)
class Op:
    """An averaging operation, e.g. Op("d4"), Op("t2", n=1), Op("t2", n=1, frozen=True). Modes: see args.py.

    Finite groups are averaged over all elements. Shift groups average over n random elements (with
    replacement), drawn at every step, or once per rollout if frozen."""

    mode: str
    n: int | None = None  # number of random elements (shift groups only)
    ax: int = 0  # axis of the reflection (d1) or the shifts (s1)
    frozen: bool = False  # draw the random elements once per rollout instead of at every step

    def __post_init__(self):
        assert self.mode in FINITE_GROUPS + SHIFT_GROUPS, f"unknown mode {self.mode!r}"
        assert (self.n is not None) == (self.mode in SHIFT_GROUPS), f"{self.mode}: n is given for shifts only"

    @property
    def random(self) -> bool:
        """True if elements are drawn at random; such ops are evaluated once per seed."""
        return self.n is not None

    @property
    def label(self) -> str:
        """Name of the op in result files, e.g. "d4", "d1_ax0", "s1_n4_ax0", "t2_n1_frozen"."""
        parts = [self.mode]
        if self.n is not None:
            parts.append(f"n{self.n}")
        if self.mode in ("d1", "s1"):
            parts.append(f"ax{self.ax}")
        if self.frozen:
            parts.append("frozen")
        return "_".join(parts)


# One group element: rotate by rot * 90°, then reflect axis flip (None = no reflection),
# then shift periodically by shift = (sx, sy) grid points.
G = namedtuple("G", ["rot", "flip", "shift"], defaults=[0, None, (0, 0)])


def group_elements(op: Op, resolution, rng: np.random.Generator | None = None) -> list[G]:
    """Group elements averaged over by op in one step. Random elements are drawn from rng.

    Example: Op("d1", ax=0) -> [G(), G(flip=0)];  Op("s1", n=2, ax=0) -> [G(shift=(37, 0)), G(shift=(5, 0))]
    """
    match op.mode:
        case "none":
            return [G()]
        case "d1":
            return [G(), G(flip=op.ax)]
        case "d4":
            return [G(rot=k) for k in range(4)] + [G(rot=k, flip=0) for k in range(4)]
        case "s1":
            shifts = rng.integers(0, resolution[op.ax], op.n)
            return [G(shift=(int(s), 0) if op.ax == 0 else (0, int(s))) for s in shifts]
        case "t2":
            shifts = rng.integers(0, resolution, size=(op.n, 2))
            return [G(shift=(int(sx), int(sy))) for sx, sy in shifts]


def transform(x: torch.Tensor, layout: FieldLayout, g: G) -> torch.Tensor:
    """Fields x (..., X, Y, F) transformed by g: rotate, then flip, then shift."""
    x = layout.rot(x, g.rot)
    if g.flip is not None:
        x = layout.flip(x, g.flip)
    return torch.roll(x, g.shift, SPATIAL_DIMS)


def inverse(x: torch.Tensor, layout: FieldLayout, g: G) -> torch.Tensor:
    """Undo transform(x, layout, g): shift back, flip, rotate back."""
    x = torch.roll(x, (-g.shift[0], -g.shift[1]), SPATIAL_DIMS)
    if g.flip is not None:
        x = layout.flip(x, g.flip)
    return layout.rot(x, -g.rot)


def symmetry_violations(op: Op, boundary_conditions, resolution) -> list[str]:
    """Reasons why op does not map the domain onto itself ([] if it does).

    boundary_conditions: (2, 2) codes [axis][low side, high side], e.g. [[2, 2], [0, 0]] for
    periodic in x and walls in y. Example: Op("t2") on that domain -> ["shifts along y need ..."]
    """
    bc = [[int(v) for v in sides] for sides in boundary_conditions]

    def describe(a):
        return f"{'xy'[a]}: {BC_NAMES[bc[a][0]]}/{BC_NAMES[bc[a][1]]}"

    problems = []
    if op.mode == "d4":
        if resolution[0] != resolution[1]:
            problems.append(f"rotations need a square grid, got {tuple(resolution)}")
        if len({*bc[0], *bc[1]}) > 1:
            problems.append(f"rotations need the same boundary on all sides ({describe(0)}, {describe(1)})")
    reflected_axes = {"d1": [op.ax], "d4": [0, 1]}.get(op.mode, [])
    for a in reflected_axes:
        if bc[a][0] != bc[a][1]:
            problems.append(f"reflecting {'xy'[a]} swaps different boundaries ({describe(a)})")
    shifted_axes = {"s1": [op.ax], "t2": [0, 1]}.get(op.mode, [])
    for a in shifted_axes:
        if bc[a] != [2, 2]:
            problems.append(f"shifts along {'xy'[a]} need periodic boundaries ({describe(a)})")
    return problems


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


def get_stats(metadata, device, constant: bool = False):
    """Per-channel (mean, std) tensors of the time-varying (or constant) fields, from stats.yaml.

    The std is clipped at 1e-4, as The Well does for training."""
    names = metadata.constant_field_names if constant else metadata.field_names
    layout = FieldLayout(names, device)
    with open(os.path.join(well_base_path, metadata.dataset_name, "stats.yaml")) as f:
        stats = yaml.safe_load(f)
    # stats.yaml has one entry per field: a number for scalars, a list for vectors and tensors
    mean = np.concatenate([np.ravel(stats["mean"][name]) for name in layout.field_names])
    std = np.concatenate([np.ravel(stats["std"][name]) for name in layout.field_names])
    std = np.maximum(std, 1e-4)
    return torch.tensor(mean, dtype=torch.float32, device=device), torch.tensor(std, dtype=torch.float32, device=device)
