"""A dictionary of short expression profiles learned only from training cells."""

from dataclasses import dataclass

import numpy as np
import torch

from src.nn.pop_fm.epsilon.spectral_population import MomentBasis


def fit_dictionary(values, depth):
    """Split by detection pattern, then by the highest within-node variance."""
    x = np.asarray(values, dtype=np.float32)
    if (
        x.ndim != 2
        or not len(x)
        or not 1 <= x.shape[1] <= depth <= 16
        or not np.isfinite(x).all()
        or (x < 0).any()
    ):
        raise ValueError("Invalid dictionary fit")
    k = x.shape[1]
    cols = np.arange(k)
    count = 2**depth
    pattern = np.zeros(len(x), dtype=np.int64)
    for j in range(k):
        pattern = 2 * pattern + (x[:, j] > 0)
    fallback = x.sum(0, dtype="f8") / np.maximum(1, (x > 0).sum(0))
    last = (((np.arange(2**k)[:, None] >> (k - 1 - cols)) & 1) * fallback).astype("f4")
    axis = np.zeros(count, dtype=np.int64)
    threshold = np.zeros(count, dtype=np.float32)
    rows = np.arange(len(x))
    for level in range(k, depth + 1):
        n = 2**level
        mass = np.bincount(pattern, minlength=n)
        means = last.copy()
        variance = np.zeros_like(means)
        active = mass > 0
        for j in cols:
            a = x[:, j].astype("f8")
            mu = np.bincount(pattern, a, minlength=n) / np.maximum(1, mass)
            means[active, j] = mu[active]
            var = (
                np.bincount(pattern, a * a, minlength=n) / np.maximum(1, mass) - mu * mu
            )
            variance[active, j] = np.maximum(0, var[active])
        if level == depth:
            break
        split = np.argmax(variance, axis=1)
        axis[n : 2 * n] = split
        cut = means[np.arange(n), split]
        threshold[n : 2 * n] = cut
        pattern = 2 * pattern + (x[rows, split[pattern]] > cut[pattern])
        last = means.repeat(2, axis=0)
    return {"axis": axis, "threshold": threshold, "centers": means, "mass": mass}


@dataclass
class BlockTree:
    axis: torch.Tensor
    threshold: torch.Tensor
    centers: torch.Tensor

    @classmethod
    def load(cls, table, device):
        obj = cls(
            *(
                torch.as_tensor(table[k], device=device)
                for k in ("axis", "threshold", "centers")
            )
        )
        n, q = obj.centers.shape
        if (
            n & (n - 1)
            or n < 2**q
            or obj.axis.shape != (n,)
            or obj.threshold.shape != (n,)
        ):
            raise ValueError("Invalid dictionary size")
        if (
            not torch.isfinite(obj.centers).all()
            or (obj.centers < 0).any()
            or not torch.isfinite(obj.threshold).all()
            or (obj.axis < 0).any()
            or (obj.axis >= q).any()
        ):
            raise ValueError("Invalid expression tree")
        return obj

    @property
    def width(self):
        return self.centers.shape[1]

    def encode(self, x):
        q = self.width
        if x.ndim != 2 or x.shape[1] % q:
            raise ValueError("Incomplete gene blocks")
        blocks = x.reshape(-1, q)
        rows = torch.arange(len(blocks), device=x.device)
        branch = torch.ones(len(blocks), device=x.device, dtype=torch.long)
        for j in range(q):
            branch = 2 * branch + (blocks[:, j] > 0)
        n = len(self.centers)
        for _ in range(n.bit_length() - 1 - q):
            go = blocks[rows, self.axis[branch]] > self.threshold[branch]
            branch = 2 * branch + go
        return (branch - n).reshape(len(x), -1)


class BlockPopulation(MomentBasis):
    def __init__(self, pc, width, tree, device, *, cross_dtype=torch.float32):
        super().__init__(pc, width, width, device)
        g = len(self.loc)
        self.padding = (-g) % tree.width
        self.tree = tree
        if cross_dtype not in (torch.float32, torch.float64):
            raise ValueError("Cross moments require single or double precision")
        self.cross_dtype = cross_dtype
        side = width + 1
        self.size = 2 * side * (side + 1) + (cross_dtype.itemsize // 4) * side * (
            (g + self.padding) // tree.width
        )

    def encode(self, x):
        u = self.project(x)
        # Only averages cross the model boundary. No per-row code stream.
        if self.padding:
            x = torch.nn.functional.pad(x, (0, self.padding))
        val = self.tree.encode(x).double() * (2 / (len(self.tree.centers) - 1)) - 1
        return self.compress(u, val, x.new_empty(0), cross_dtype=self.cross_dtype)

    def leaves(self, z):
        limit = len(self.tree.centers) - 1
        return (
            ((z.scores[:, self.width :] + 1) * (limit / 2))
            .round()
            .long()
            .clamp(0, limit)
        )

    def support_leaves(self, z, n):
        if n < 1:
            raise ValueError("Expected a positive support size")
        c = torch.cumsum(z.probabilities, dim=0)
        grid = (torch.arange(n, device=self.device, dtype=c.dtype) + 0.5) / n
        ids = torch.searchsorted(c / c[-1], grid, right=True).clamp_max(len(c) - 1)
        return self.leaves(z)[ids]

    def support(self, z, n):
        return (
            self.tree.centers[self.support_leaves(z, n)]
            .reshape(n, -1)[:, : len(self.loc)]
            .contiguous()
        )

    def decode(self, code, *, support_size, cells, seed):
        if cells < 1:
            raise ValueError("Expected a positive output count")
        x = self.support(self.recover(code), support_size)
        idx = np.random.default_rng(seed).integers(support_size, size=cells)
        return x[torch.as_tensor(idx, device=self.device)]
