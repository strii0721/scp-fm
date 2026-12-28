"""Separate the known training-condition mean from within-condition variation."""

import math
import sys

import numpy as np
import torch

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_143 import root
from src.cli.scp_fm.exp_148 import run
from src.nn.sc_fm.joint import tensor

out = root.parent / "exp_149"


def centers(m, train):
    b = m.field.codec.model.codec
    raw = np.concatenate(
        [m.chart.cross.take(b.take(train["full"])), train["high"]], axis=-1
    )
    z = m.coordinates(raw)
    j = m.chart.j + 1
    bias = (z[:, 1:].mean(1) - z[:, 0]).mean(0)
    result = z[:, 0].copy()
    result[:, j:] += bias[j:]
    return result


def recenter(m, z1, move, p):
    a = np.load(root / p.name / "training.npz")
    target = tensor(centers(m, a) * math.sqrt(m.width))
    delta = target - move
    sections = list(m.chart.sections) + [np.arange(m.width)]

    def details(x):
        n = x.shape[1]
        v = x.var(dim=1)
        sq = x.mean(1).square() - v / n
        return [
            [float(q[:, j].mean(0).sum() / m.width) for j in sections] for q in [v, sq]
        ]

    regular, original = details(z1)
    within, residual = details(z1 - delta[:, None])
    np.testing.assert_allclose(regular, within, rtol=1e-5)
    print("conditional residual", p.name, regular[-1], original[-1], residual[-1])
    np.savez(
        p / "training_centers.npz",
        truth=target.numpy(),
        estimate=move.numpy(),
        sizes=[len(x) for x in sections],
        within=within,
        original=original,
        residual=residual,
    )
    return delta


if __name__ == "__main__":
    torch.set_num_threads(1)
    for panel in sys.argv[1:] or ["H1", *panels]:
        run(panel, out, recenter)
