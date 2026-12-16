"""Data loading, errors, and group-averaged rollouts of a pretrained model.

    setup_device              CUDA device from config (CPU with a warning if there is none)
    open_dataset              WellDataset with one item per full trajectory, unnormalized
    load_trajectory           frames (T, X, Y, F) and constant fields of one trajectory
    preprocess, postprocess   physical <-> normalized fields (z-score with stats.yaml)
    GroupAveragedModel        pretrained model + averaging; rolls out many ops at once
    rollout_errors            VRMSE and spread of the rollouts of all ops from one start frame
    rollout_fields            fields of the rollouts of all ops from one start frame (for the snapshot figures)

Rollout from start frame s with n_in = 4 input frames, in normalized units:
    window = frames[s : s+4]  ->  predict frame s+4  ->  window = frames[s+1 : s+4] + prediction  ->  ...
Each prediction is the average  mean_g  g^-1( model( g(window) ) )  over the elements g of an op.
The spread is the variance of these predictions around their mean (the orbit variance).
"""

import math
import sys
import warnings

import torch
from einops import rearrange
from the_well.benchmark import metrics as well_metrics
from the_well.benchmark import models as well_models
from the_well.data import WellDataset

import config as cfg
from funcs import FieldLayout, G, get_stats, group_elements, inverse, transform

# --------------------------------------------------------------------------------------
# Device and data
# --------------------------------------------------------------------------------------


def setup_device() -> torch.device:
    """config.device with TF32 / cuDNN settings applied, or the CPU (with a warning) without CUDA."""
    if not torch.cuda.is_available():
        warnings.warn("CUDA is not available: running on the CPU, which is very slow.")
        return torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
    torch.backends.cudnn.allow_tf32 = cfg.tf32
    torch.backends.cudnn.benchmark = True  # pick the fastest convolution algorithms
    return torch.device(cfg.device)


def open_dataset(name: str, return_grid: bool = False) -> WellDataset:
    """The config.split of a dataset; item i is the full trajectory i, without normalization
    (with return_grid: also its "space_grid" (X, Y, 2)). Frames per trajectory: ds.n_steps_per_trajectory[0]."""
    return WellDataset(
        well_base_path=cfg.well_base_path,
        well_dataset_name=name,
        well_split_name=cfg.split,
        n_steps_input=cfg.n_steps_input,
        full_trajectory_mode=True,
        max_rollout_steps=sys.maxsize,  # the_well's default of 100 would cut longer trajectories
        use_normalization=False,  # we normalize ourselves (preprocess / postprocess)
        return_grid=return_grid,
    )


def load_trajectory(ds: WellDataset, i: int, device):
    """Trajectory i as (frames (T, X, Y, F), constant fields (X, Y, C) or None), physical units."""
    item = ds[i]
    frames = torch.cat([item["input_fields"], item["output_fields"]]).to(device)
    constants = item.get("constant_fields")
    if constants is not None:
        constants = constants.to(device)
    return frames, constants


def preprocess(x, mu, sigma):
    """Physical fields -> normalized fields."""
    return (x - mu) / sigma


def postprocess(x, mu, sigma):
    """Normalized fields -> physical fields."""
    return sigma * x + mu


def variance_scaled(spread, ref):
    """spread (J, F) in physical units squared -> VMSE units: divided by the spatial variance of
    ref (X, Y, F), as the_well's VMSE does. VRMSE^2 and this spread are then directly comparable."""
    return spread / (torch.std(ref, dim=(0, 1)) ** 2 + 1e-7)


# --------------------------------------------------------------------------------------
# Group-averaged model
# --------------------------------------------------------------------------------------


class GroupAveragedModel:
    """The pretrained model of a dataset, with averaging, on physical fields.

    In each step, every element of every rollout gives one model input. All inputs are stacked
    and evaluated in batches of at most max_rows samples; when the GPU runs out of memory,
    max_rows is halved and the batch retried.
    """

    def __init__(self, name: str, metadata, device):
        """Load the pretrained model of dataset name (config.model_repo) and the dataset's stats."""
        model_class = getattr(well_models, cfg.model_class)
        model = model_class.from_pretrained(cfg.model_repo.format(dataset=name)).to(device).eval()
        self.compiled = cfg.compile and device.type == "cuda"
        self.model = torch.compile(model) if self.compiled else model
        self.max_rows = cfg.max_rows
        self.device = device
        self.metadata = metadata
        self.resolution = tuple(metadata.spatial_resolution)
        self.layout = FieldLayout(metadata.field_names, device)
        self.constant_layout = FieldLayout(metadata.constant_field_names, device)
        self.mu, self.sigma = get_stats(metadata, device)
        if self.constant_layout.n_channels > 0:
            self.constant_mu, self.constant_sigma = get_stats(metadata, device, constant=True)

    def normalized_constants(self, constants):
        """Constant fields (X, Y, C) in physical units -> normalized; None stays None."""
        if constants is None:
            return None
        return preprocess(constants, self.constant_mu, self.constant_sigma)

    def transform_normalized(self, x, g, undo=False, constant=False):
        """Group element g (its inverse if undo) applied to normalized fields x (..., X, Y, F).

        The transform acts on the physical fields: the per-channel normalization is not symmetric in
        general (e.g. D_xy has a nonzero mean that a reflection flips; v_x and v_y have different
        std), so transforming normalized fields directly would not be the true symmetry.
        Pure shifts commute with the normalization and are applied directly."""
        if g == G():
            return x
        layout = self.constant_layout if constant else self.layout
        if g.rot == 0 and g.flip is None:
            return inverse(x, layout, g) if undo else transform(x, layout, g)
        mu, sigma = (self.constant_mu, self.constant_sigma) if constant else (self.mu, self.sigma)
        physical = postprocess(x, mu, sigma)
        physical = inverse(physical, layout, g) if undo else transform(physical, layout, g)
        return preprocess(physical, mu, sigma)

    def model_input(self, window, constants, g):
        """Model input (Ti*F + C, X, Y) from normalized window (Ti, X, Y, F) and constants (X, Y, C)
        or None, both transformed by group element g."""
        x = rearrange(self.transform_normalized(window, g), "t x y f -> (t f) x y")
        if constants is not None:
            c = rearrange(self.transform_normalized(constants, g, constant=True), "x y c -> c x y")
            x = torch.cat([x, c])
        return x

    def run_model(self, x):
        """Model outputs (B, F, X, Y) for inputs x (B, C, X, Y), in equal batches of at most max_rows."""
        n_batches = math.ceil(len(x) / self.max_rows)
        size = math.ceil(len(x) / n_batches)
        outputs = []
        for batch in torch.split(x, size):
            out = self._try_model(batch, size)
            if out is None:
                # Out of memory. The retry happens here, outside the except block in
                # _try_model, so that the memory of the failed call has been freed.
                torch.cuda.empty_cache()
                self.max_rows = max(1, size // 2)
                warnings.warn(f"GPU out of memory: reducing to {self.max_rows} samples per model call")
                out = self.run_model(batch)
            outputs.append(out)
        return torch.cat(outputs)

    def _try_model(self, batch, size):
        """Model output for batch, or None if the GPU ran out of memory.

        The batch is padded with zeros to size samples: the compiled model then always sees
        the same batch size and is not recompiled."""
        padding = batch.new_zeros(size - len(batch), *batch.shape[1:])
        try:
            return self.model(torch.cat([batch, padding]))[: len(batch)]
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
            return None

    def averaged_step(self, windows, constants, ops, elements):
        """Averaged next frame of each rollout and the spread of the averaged predictions, normalized units.

        windows: (J, Ti, X, Y, F), one per op; constants: normalized (X, Y, C) or None;
        elements[j]: the group elements of rollout j.
        Returns prediction (J, X, Y, F) and spread (J, F): the variance of the n predictions of a
        rollout around their mean, averaged over space; divided by n - 1 for randomly drawn
        elements (unbiased), by n for a whole group; NaN for n = 1."""
        inputs, owners = [], []  # owners[i] = (rollout j, group element to undo) of inputs[i]
        for j, members in enumerate(elements):
            for g in members:
                inputs.append(self.model_input(windows[j], constants, g))
                owners.append((j, g))
        x = torch.nan_to_num(torch.stack(inputs))  # as the_well's data formatter
        outputs = rearrange(self.run_model(x), "b f x y -> b x y f")

        back = [[] for _ in elements]  # back-transformed predictions per rollout
        for (j, g), out in zip(owners, outputs):
            back[j].append(self.transform_normalized(out, g, undo=True))
        prediction = torch.empty_like(windows[:, -1])
        spread = torch.full((len(back), self.layout.n_channels), torch.nan, device=self.device)
        for j, predictions in enumerate(back):
            h = torch.stack(predictions)  # (n, X, Y, F)
            prediction[j] = h.mean(0)
            if len(h) > 1:
                spread[j] = h.var(0, correction=1 if ops[j].random else 0).mean(dim=(0, 1))
        return prediction, spread

    def rollout(self, frames, constants, start, n_pred, ops, rngs):
        """Yield (prediction, spread) for the frames start, start+1, ..., start + n_in + n_pred - 1,
        for the rollout of every op: first the n_in input frames, then the predictions.

        prediction: (J, X, Y, F), physical units; spread: (J, F), physical units squared (see
        averaged_step), None for the input frames. frames: (T, X, Y, F) and constants: (X, Y, C)
        or None, physical units. rngs: numpy Generator per op (None for finite groups).
        Frozen ops draw their elements once, the others at every step."""
        n_in = cfg.n_steps_input
        constants = self.normalized_constants(constants)
        window = preprocess(frames[start : start + n_in], self.mu, self.sigma)
        windows = window.expand(len(ops), -1, -1, -1, -1)  # (J, n_in, X, Y, F), the same for every op
        frozen = [group_elements(op, self.resolution, rng) if op.frozen else None for op, rng in zip(ops, rngs)]
        for t in range(n_in):
            yield postprocess(windows[:, t], self.mu, self.sigma), None
        for _ in range(n_pred):
            elements = [f if f is not None else group_elements(op, self.resolution, rng)
                        for f, op, rng in zip(frozen, ops, rngs)]
            prediction, spread = self.averaged_step(windows, constants, ops, elements)
            yield postprocess(prediction, self.mu, self.sigma), spread * self.sigma**2
            windows = torch.cat([windows[:, 1:], prediction[:, None]], dim=1)


def rollout_errors(model: GroupAveragedModel, frames, constants, start, n_pred, ops, rngs, progress=None) -> dict:
    """VRMSE and spread of the rollouts of all ops from frame start, against the reference frames.

    Returns {"VRMSE": (J, n_in + n_pred, F), "spread": (J, n_in + n_pred, F)} on the CPU. spread: the
    variance of the averaged predictions in VMSE units (NaN for the input frames and for n = 1). Time
    index t belongs to frame start + t; the first n_in entries are the input frames themselves (error ~0)."""
    vrmse, spreads = [], []
    for t, (prediction, spread) in enumerate(model.rollout(frames, constants, start, n_pred, ops, rngs)):
        ref = frames[start + t]
        e = well_metrics.VRMSE.eval(prediction, ref.expand_as(prediction), meta=model.metadata)  # (J, F)
        vrmse.append(e)
        spreads.append(torch.full_like(e, torch.nan) if spread is None else variance_scaled(spread, ref))
        if progress is not None:
            progress.update(1)
    return {"VRMSE": torch.stack(vrmse, dim=1).cpu(), "spread": torch.stack(spreads, dim=1).cpu()}


def rollout_fields(model: GroupAveragedModel, frames, constants, start, n_pred, ops, rngs):
    """Fields (J, n_in + n_pred, X, Y, F) of the rollouts of all ops from frame start, physical units, on the
    CPU; time index t belongs to frame start + t (the first n_in entries are the input frames)."""
    return torch.stack([prediction.cpu() for prediction, _ in model.rollout(frames, constants, start, n_pred, ops, rngs)],
                       dim=1)
