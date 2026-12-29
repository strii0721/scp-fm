"""A common cell network with switchable, mass-weighted alpha pooling.

All fitted quantities are shared training parameters. A per-input message has
exactly K*(d+1) float32 numbers. Decoding needs only that matrix and a seed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import softmax
from torch import nn

MAX_EXPRESSION = math.log1p(10000)


class CellNetwork(nn.Module):
    def __init__(self, genes, hidden, width, frozen=False):
        super().__init__()
        self.genes, self.width = genes, width
        self.spec = {"genes": genes, "hidden": hidden, "width": width, "frozen": frozen}
        self.register_buffer("location", torch.zeros(genes))
        self.register_buffer("scale", torch.ones(genes))
        self.register_buffer("prior", torch.zeros(3 * genes))
        if frozen:
            self.encoder = nn.Linear(genes, width, bias=False).requires_grad_(False)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(genes, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, width),
            )
        self.normal = nn.LayerNorm(width, elementwise_affine=False)
        self.decoder = nn.Sequential(
            nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, genes * 3)
        )
        # Fix the initially learned correction near the unconditional training fit.
        with torch.no_grad():
            self.decoder[-1].weight.mul_(0.25)
            self.decoder[-1].bias.zero_()

    @torch.no_grad()
    def fit_location(self, training):
        x = training
        sigma, mu = torch.std_mean(x, dim=0)
        self.location.copy_(mu)
        self.scale.copy_(sigma.clamp_min(0.1))
        nz = x > 0
        v = torch.log(x.clamp_min(1e-6)) * nz
        freq = nz.sum(0)
        p = (freq + 0.5) / (len(x) + 1)
        loc = v.sum(0) / freq.clamp_min(1)
        tau = (
            (v.square().sum(0) / freq.clamp_min(1) - loc.square())
            .clamp_min(0.0225)
            .sqrt()
        )
        self.prior.copy_(torch.cat([torch.logit(p), loc, tau.log()]))

    def features(self, x):
        return self.normal(self.encoder((x - self.location) / self.scale).float())

    def params(self, h):
        logit, mu, logsd = (self.decoder(h).float() + self.prior).chunk(3, dim=-1)
        return logit, mu, logsd.clamp(-3.5, 0.25)

    def loss(self, x):
        score, mu, ls = self.params(self.features(x))
        pos = (x > 0).float()
        nll = F.binary_cross_entropy_with_logits(score, pos)
        r = (x.clamp_min(1e-6).log() - mu) * torch.exp(-ls)
        return nll + ((ls + 0.5 * r.square()) * pos).mean()

    @torch.no_grad()
    def expected(self, h):
        """Conditional expectation of the capped, zero-inflated lognormal."""
        z, mu, ls = self.params(h)
        sd = ls.exp()
        t = (math.log(MAX_EXPRESSION) - mu) / sd
        positive = (mu + 0.5 * sd.square()).exp() * torch.special.ndtr(
            t - sd
        ) + MAX_EXPRESSION * torch.special.ndtr(-t)
        return (z.sigmoid() * positive).clamp(0, MAX_EXPRESSION)


def balanced(cost):
    """Minimum-cost equal mass assignment for compatible sample counts."""
    n, k = cost.shape
    factor = max(n, k)
    if factor % min(n, k):
        raise ValueError("One count must divide the other for exact equal masses")
    matrix = np.repeat(np.repeat(cost, factor // n, 0), factor // k, 1)
    row, col = linear_sum_assignment(matrix)
    w = np.zeros_like(cost, dtype=float)
    np.add.at(w, (row // (factor // n), col // (factor // k)), n / factor)
    return w


def pool(h, anchors, temperature, method):
    """Centers store mass and mass times latent features, including empty centers."""
    x = np.asarray(h, dtype=np.float64)
    k, d = anchors.shape
    if not len(x) or x.ndim != 2 or x.shape[1] != d or not np.isfinite(x).all():
        raise ValueError("Invalid cell features")
    # Canonicalize ties before optimization, including duplicated populations.
    if method == "balanced":
        view = np.ascontiguousarray(x).view(f"V{d * 8}").ravel()
        x = x[np.argsort(view, kind="stable")]
    cost = cdist(x, anchors, "sqeuclidean") / d
    if method == "soft":
        w = softmax(-cost / temperature, axis=1)
    elif method == "nearest":
        w = np.eye(k)[cost.argmin(1)]
    elif method == "balanced":
        w = balanced(cost)
    else:
        raise ValueError(method)
    values = np.concatenate([np.ones((len(x), 1)), x / np.sqrt(d)], axis=1)
    return (w.T @ values / len(x)).astype(np.float32)


class NeuralPopulation:
    """Decode iid cells from the fixed, continuous population matrix."""

    def __init__(self, network, anchors, temperature, genes):
        self.net = network.eval()
        self.anchors = np.asarray(anchors, dtype=np.float64)
        self.temperature = float(temperature)
        self.genes = tuple(genes)
        if (
            self.anchors.ndim != 2
            or network.width != self.anchors.shape[1]
            or not np.isfinite(self.anchors).all()
            or not np.isfinite(self.temperature)
            or self.temperature <= 0
            or len(self.genes) != network.genes
            or len(set(self.genes)) != network.genes
        ):
            raise ValueError("Invalid cell network or center set")

    @property
    def size(self):
        return len(self.anchors) * (1 + self.net.width)

    @torch.no_grad()
    def cells(self, x):
        x = np.asarray(x, dtype="f", order="C")
        if (
            x.ndim != 2
            or not x.size
            or x.shape[1] != len(self.genes)
            or not np.isfinite(x).all()
            or x.min() < 0
        ):
            raise ValueError("Expected a nonempty log1p population in training order")
        device = self.net.location.device
        # Use the same GEMM dimensions when a batch is duplicated or split.
        # Padding is discarded before computing any population statistics.
        # Even vectorized activations can round differently at different row
        # offsets. Canonicalize input rows before inference and restore their order.
        raw = x.view(f"V{x.dtype.itemsize * x.shape[1]}").ravel()
        _, first, inverse = np.unique(raw, return_index=True, return_inverse=True)
        x = x[first]
        size = len(self.anchors)
        out = []
        for i in range(0, len(x), size):
            batch = torch.from_numpy(x[i : i + size]).to(device)
            fixed = F.pad(batch, (0, 0, 0, size - len(batch)))
            out.append(self.net.features(fixed)[: len(batch)].cpu().numpy())
        return np.vstack(out)[inverse.ravel()]

    def encode(self, x, method="balanced"):
        return pool(self.cells(x), self.anchors, self.temperature, method)

    def encode_counts(self, x, genes, method="balanced"):
        from src.data.pop_fm.observed import log_cp10k

        if tuple(genes) != self.genes:
            raise ValueError("Training gene order required")
        return self.encode(log_cp10k(x), method)

    def unpack(self, z):
        a = np.asarray(z, dtype=float)
        if (
            a.shape != (len(self.anchors), 1 + self.net.width)
            or not np.isfinite(a).all()
        ):
            raise ValueError("Malformed population matrix")
        m = np.maximum(a[:, 0], 0.0)
        if not m.sum() > 0:
            raise ValueError("No mass")
        x = a[:, 1:] * np.sqrt(self.net.width) / m[:, None].clip(min=1e-12)
        return m / m.sum(), torch.tensor(
            x, dtype=torch.float32, device=self.net.location.device
        )

    @torch.no_grad()
    def generate(self, z, n, seed):
        if not isinstance(n, int) or n < 1:
            raise ValueError("Invalid cell count")
        p, h = self.unpack(z)
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(p), n, p=p)
        logits, mu, logsd = self.net.params(h[idx])
        u = torch.from_numpy(rng.random(mu.shape, dtype=np.float32)).to(h.device)
        e = torch.from_numpy(rng.standard_normal(mu.shape, dtype=np.float32)).to(
            h.device
        )
        positive = torch.exp((mu + e * logsd.exp()).clamp(max=math.log(MAX_EXPRESSION)))
        return ((u < logits.sigmoid()) * positive).cpu().numpy()

    def save(self, path, **info):
        path = Path(path)
        tmp = path.with_suffix(".writing")
        torch.save(
            {
                "net": self.net.state_dict(),
                "spec": self.net.spec,
                "genes": list(map(str, self.genes)),
                "anchors": torch.tensor(self.anchors),
                "temp": self.temperature,
                "info": info,
            },
            tmp,
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = CellNetwork(**state["spec"])
        net.load_state_dict(state["net"])
        return cls(
            net.to(device), state["anchors"].numpy(), state["temp"], state["genes"]
        )
