"""Separate error from a decoded support from conditional sampling error."""

import numpy as np
import torch

from src.evaluation import spectral_reconstruction as protocol
from src.evaluation.half_gene_budget import dimension
from src.evaluation.pop_diagnosis import rng

ARMS = ("iid", "fixed")
FIXED = ("fixed",)


def midpoint_support(g, z, n):
    p = z.probabilities.cpu().numpy()
    c = np.cumsum(p, dtype=np.float64)
    if not n > 0 or not c[-1] > 0 or not np.isfinite(c[-1]):
        raise ValueError("Invalid empirical mass")
    ids = np.searchsorted(c / c[-1], (np.arange(n) + 0.5) / n, side="right").clip(
        max=len(c) - 1
    )
    return g.assign(z, ids, np.full((n, z.marginal.shape[0]), 0.5, dtype=np.float32))[
        "corrected"
    ]


def draw(cfg, g, z, n, seeds, li, j, r):
    support = midpoint_support(g, z, n)
    ids = np.array([rng(cfg, 51, s, li, j, r).integers(n, size=n) for s in seeds])
    return {
        "fixed": support[None],
        "iid": support[torch.as_tensor(ids, device=support.device)],
    }


def evaluate(cfg, data, models, li, home, device):
    return protocol.evaluate_spectral(
        cfg,
        data,
        models,
        li,
        home,
        device,
        dimension,
        arms=ARMS,
        fixed=FIXED,
        draw=draw,
    )


def report(cfg, names, home, tau):
    return protocol.report(cfg, names, home, tau, arms=ARMS, fixed=FIXED)
