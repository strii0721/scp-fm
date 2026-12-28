"""Data-fitted scalar dictionaries and an additive, fixed-shape population code."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def _dictionary(x, k, resolution):
    """Lloyd updates using prefix sums of sorted positive training values."""
    n = len(x)
    if n < k or x[0] <= 0 or x[0] == x[-1] and k > 1:
        return None
    prefix = np.zeros(n + 1, np.float64)
    np.cumsum(x, dtype=np.float64, out=prefix[1:])
    centers = x[((np.arange(k) + 0.5) * n / k).astype(int)].astype(float)
    if np.min(np.diff(centers), initial=np.inf) <= 0:
        centers = np.linspace(x[0], x[-1], k)
    previous = None
    while True:
        splits = np.searchsorted(x, (centers[1:] + centers[:-1]) * 0.5, side="right")
        if previous is not None and np.array_equal(previous, splits):
            break
        idx = np.r_[0, splits, n]
        lengths = np.diff(idx)
        if not lengths.all():
            return None
        centers = np.diff(prefix[idx]) / lengths
        previous = splits
    # Integrate the empirical quantile function over equal probability bins.
    t = idx[:-1, None] + lengths[:, None] * (np.arange(resolution + 1) / resolution)
    loc = t.astype(np.int64)
    area = prefix[loc] + (t - loc) * x[loc.clip(max=n - 1)]
    ratios = np.diff(area, axis=1) * resolution / lengths[:, None] / centers[:, None]
    if (ratios <= 0).any() or not np.isfinite(ratios).all():
        raise ValueError("Non-positive training templates")
    return centers, ratios


def fit_tables(x, ks, resolution):
    """The caller passes only the training cells, including training controls."""
    if x.ndim != 2 or not np.isfinite(x).all() or np.min(x) < 0:
        raise ValueError("Expected finite nonnegative expression")
    positive = np.sort(x[x > 0])
    fallbacks = {k: _dictionary(positive, k, resolution) for k in ks}
    if any(t is None for t in fallbacks.values()):
        raise ValueError("Insufficient positive training support")
    del positive
    fits = {k: [] for k in ks}
    for col in x.T:
        observed = np.sort(col[col > 0])
        for k in ks:
            result = _dictionary(observed, k, resolution)
            centers, shapes = result if result is not None else fallbacks[k]
            fits[k].append((centers, shapes, result is None))
    return {
        k: {
            "centers": np.stack([t[0] for t in v]).astype("f4"),
            "templates": np.stack([t[1] for t in v]).astype("f4"),
            "pooled": np.array([t[2] for t in v]),
        }
        for k, v in fits.items()
    }


@dataclass
class Marginal:
    centers: torch.Tensor
    templates: torch.Tensor

    @classmethod
    def load(cls, arrays, device):
        return cls(
            *(
                torch.as_tensor(arrays[k], device=device)
                for k in ("centers", "templates")
            )
        )

    def encode(self, x):
        """Only the averages cross the encoder/decoder boundary."""
        if x.ndim != 2 or x.shape[1] != len(self.centers) or not len(x):
            raise ValueError("Wrong cell dimensions")
        cuts = (self.centers[:, 1:] + self.centers[:, :-1]) * 0.5
        values = x.T.contiguous()
        loc = torch.searchsorted(cuts, values)
        weights = (values > 0).to(x)
        mass = torch.zeros_like(self.centers).scatter_add_(1, loc, weights)
        offsets = values / self.centers.gather(1, loc) - 1
        response = torch.zeros_like(mass).scatter_add_(1, loc, weights * offsets)
        return torch.stack((mass, response), dim=-1) / len(x)

    def components(self, code):
        if code.shape != (*self.centers.shape, 2):
            raise ValueError("Wrong code dimensions")
        # This extension is also defined for approximate latent endpoints.
        p = code[:, :, 0].clamp_min(0)
        denom = p.sum(1, keepdim=True).clamp_min(1)
        means = self.centers * (
            1 + code[:, :, 1] / torch.where(p > 0, p, torch.ones_like(p))
        )
        return p / denom, means.clamp_min(0)

    def draw(self, code, uniform):
        p, means = self.components(code)
        if uniform.ndim != 2 or uniform.shape[1] != len(p):
            raise ValueError("Noise must be [cells, genes]")
        u = uniform.T.contiguous().clamp(0, 1 - torch.finfo(uniform.dtype).eps / 2)
        # The missing mass is a point mass at zero. Use reverse cumulative
        # sums to avoid turning an empty last interval into a positive draw.
        starts = 1 - p.flip(1).cumsum(1).flip(1)
        slot = torch.searchsorted(starts, u, right=True) - 1
        i = slot.clamp_min(0)
        width = p.gather(1, i)
        v = (u - starts.gather(1, i)) / torch.where(
            width > 0, width, torch.ones_like(width)
        )
        m = self.templates.shape[2]
        bins = (v * m).long().clamp(0, m - 1)
        res = self.templates.flatten(1).gather(1, i * m + bins)
        result = means.gather(1, i) * res
        return result.masked_fill((slot < 0) | (width == 0), 0).T.contiguous()

    def energy(self, x):
        """Expected per-gene energy distance to each validation population.

        Compare the two CDFs analytically, without tuning to Monte Carlo draws.
        """
        p, means = self.components(self.encode(x))
        m = self.templates.shape[-1]
        atoms = (self.templates * means[:, :, None]).flatten(1)
        masses = (p[:, :, None].expand_as(self.templates) / m).flatten(1)
        zeros = 1 - p.sum(1, keepdim=True)
        values = torch.cat((x.T, atoms, torch.zeros_like(zeros)), dim=1)
        weights = torch.cat((torch.full_like(x.T, -1 / len(x)), masses, zeros), dim=1)
        ordered, idx = values.sort(dim=1)
        diff = weights.gather(1, idx).double().cumsum(1)
        return (2 * diff[:, :-1].square() * ordered.diff(dim=1)).sum(1).mean().item()


def select(scores):
    """One standard error rule using conditions as units."""
    best = min(scores, key=lambda k: np.mean(scores[k]))
    bound = np.mean(scores[best]) + np.std(scores[best], ddof=1) / np.sqrt(
        len(scores[best])
    )
    return min(k for k, v in scores.items() if np.mean(v) <= bound)
