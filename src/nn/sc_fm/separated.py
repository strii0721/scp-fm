"""Separate a learned training subspace from shared block modulation."""

import numpy as np
import torch
from torch import nn

from src.nn.sc_fm.block_velocity import IntervalBlocks
from src.nn.sc_fm.joint import tensor


class Separated(IntervalBlocks):
    def __init__(self, q, lengths, scale, axes, hidden=96):
        super().__init__(q, lengths, scale, hidden)
        a = tensor(axes).contiguous()
        if (
            a.shape[0] != len(q)
            or a.ndim != 2
            or not torch.allclose(a.T @ a, torch.eye(a.shape[1]), atol=2.0e-5)
        ):
            raise ValueError("Expected orthonormal directions in the full state")
        self.register_buffer("axes", a)
        self.coefficient = nn.Linear(48, 1)
        nn.init.zeros_(self.coefficient.weight)
        nn.init.zeros_(self.coefficient.bias)

    @classmethod
    def of(cls, m, axes):
        return cls(
            m.field.basis,
            [len(i) for i in m.chart.sections],
            np.sqrt(m.width * np.diag(m.field.c0)),
            axes,
        )

    def project(self, x):
        return (x @ self.axes) @ self.axes.T

    def modulate(self, x, u, delta):
        g = self.gates[1](self.gates[0](u))
        v = self.project(x)
        y = (self.gates[2](g) + delta)[:, self.blocks] * (x - v)
        return y - self.project(y) + self.coefficient(g) * v

    @classmethod
    def load(cls, path):
        a = torch.load(path, weights_only=True, map_location="cpu")
        s = a["state"]
        obj = cls(s["q"].numpy(), a["lengths"], s["s"].numpy(), s["axes"], a["hidden"])
        obj.load_state_dict(s)
        return obj.eval(), a["scale"].numpy()
