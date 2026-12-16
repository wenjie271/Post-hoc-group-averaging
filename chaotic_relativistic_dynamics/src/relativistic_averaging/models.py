"""
The surrogate network.

ResidualMLP maps a flattened k-step window (..., k*(2D+4)) of normalized
physical states to the normalized increment (..., 2D+2) = (dt, dxvec, de, dpvec)
of the two Lorentz vectors. The phase is not an output; training.predict_step
advances it analytically.

A checkpoint records k, hidden_sizes, D and activation (hparams()), so a model
is always rebuilt with the widths of the data it was trained on.
"""

from __future__ import annotations

import torch.nn as nn

from .config import encoded_width, vector_width

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}


class ResidualMLP(nn.Module):
    """MLP over the flattened window: k*(2D+4) -> hidden_sizes -> 2D+2.

    activation defaults to ReLU, which the checkpoints written before the option
    existed were trained with, so those rebuild unchanged.
    """

    def __init__(self, k: int = 8, hidden_sizes=(128, 128, 128), D: int = 1,
                 activation: str = "relu"):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; "
                             f"choose from {sorted(ACTIVATIONS)}")
        self.D = int(D)
        self.width = encoded_width(self.D)
        self.n_out = vector_width(self.D)
        dims = [k * self.width] + list(hidden_sizes)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), ACTIVATIONS[activation]()]
        layers.append(nn.Linear(dims[-1], self.n_out))
        self.net = nn.Sequential(*layers)
        self.k = k
        self.hidden_sizes = tuple(hidden_sizes)
        self.activation = activation

    def forward(self, x):
        """x: (..., k*(2D+4)) -> (..., 2D+2)."""
        return self.net(x)

    def hparams(self) -> dict:
        """Constructor kwargs needed to rebuild this model exactly."""
        return dict(k=self.k, hidden_sizes=self.hidden_sizes, D=self.D,
                    activation=self.activation)
