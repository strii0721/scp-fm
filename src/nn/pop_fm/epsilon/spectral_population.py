"""Fixed-size sums of learned projection features and a spectral decoder.

The decoder operates on symmetric moments and per-gene marginal statistics
only. Individual rows of the input scores are never part of the interface.
"""

from typing import NamedTuple

import numpy as np
import torch

from src.nn.pop_fm.shared.sampling import systematic


class Moments(NamedTuple):
    marginal: torch.Tensor
    gram: torch.Tensor
    weighted: torch.Tensor
    cross: torch.Tensor

    def bytes_used(self):
        return sum(a.element_size() * a.numel() for a in self)


class Components(NamedTuple):
    marginal: torch.Tensor
    probabilities: torch.Tensor
    scores: torch.Tensor
    smallest_eigenvalue: float
    key_separation: float


def packed_size(genes, bins, width, d):
    """Code size in float32 equivalents. Both upper triangles are float64."""
    if min(genes, bins, width) < 1 or not width <= d <= genes:
        raise ValueError("Infeasible projection width")
    s = width + 1
    return 2 * genes * bins + 2 * s * (s + 1) + s * (d - width)


def match_columns(values, order):
    """Permute each sorted column into the order of another matrix."""
    if order.shape != values.shape:
        raise ValueError("Different matrix shapes")
    return torch.empty_like(values).scatter_(
        0, order.argsort(dim=0, stable=True), values
    )


class MomentBasis:
    """A symmetric moment pair plus arbitrary per-cell value features."""

    def __init__(self, pc, width, d, device):
        g = len(pc["location"])
        self.device = device
        self.loc = torch.as_tensor(pc["location"], device=device, dtype=torch.float32)
        self.v = torch.as_tensor(
            pc["loadings"][:, :d], device=device, dtype=torch.float32
        ).contiguous()
        self.scale = torch.as_tensor(
            pc["variance"][:width], device=device, dtype=torch.float64
        ).sqrt()
        if (
            self.v.shape != (g, d)
            or self.scale.shape != (width,)
            or self.loc.shape != (g,)
            or not torch.all(torch.isfinite(self.scale) & (self.scale > 0))
        ):
            raise ValueError("Inconsistent spectral model")
        self.width = width
        self.ix, self.iy = torch.triu_indices(width + 1, width + 1, device=device)

    def _full(self, a):
        side = self.width + 1
        z = a.new_empty((side, side))
        z[self.ix, self.iy] = a
        z[self.iy, self.ix] = a
        return z

    def project(self, x):
        if (
            x.ndim != 2
            or not len(x)
            or x.shape[1] != len(self.v)
            or x.dtype != torch.float32
        ):
            raise ValueError("Expected a nonempty float32 population")
        return ((x - self.loc) @ self.v).double()

    def compress(self, projection, values, marginal, *, cross_dtype=torch.float32):
        n = len(projection)
        h = torch.cat(
            (projection.new_ones((n, 1)), projection[:, : self.width] / self.scale), 1
        )
        r = (h.T @ h) / n
        t = (h.T @ (h * h[:, 1:2])) / n
        b = (h.T @ values.double()) / n
        return Moments(
            marginal, r[self.ix, self.iy], t[self.ix, self.iy], b.to(dtype=cross_dtype)
        )

    def factor(self, code):
        """Diagonalize the two symmetric moments shared by dictionaries."""
        if code.bytes_used() != 4 * self.size:
            raise ValueError("Unexpected number of bytes in moments")
        r, t = self._full(code.gram), self._full(code.weighted)
        values, q = torch.linalg.eigh(r)
        positive = values > values[-1] * len(r) * torch.finfo(values.dtype).eps
        if not positive.any():
            raise ValueError("Nonpositive rank")
        w = q[:, positive] * values[positive].rsqrt()
        m = w.T @ t @ w
        key, a = torch.linalg.eigh((m + m.T) / 2)
        return (
            r,
            a.T @ w.T,
            values[positive][0].item(),
            key.diff().min().item() if len(key) > 1 else 0.0,
        )

    def recover(self, code):
        """For linearly independent feature rows, recover scores up to order."""
        return self.recover_factored(code, self.factor(code))

    def recover_factored(self, code, factors):
        """Reuse a decomposition only when gram and weighted are identical."""
        r, transform, smallest, separation = factors
        l = transform @ torch.cat((r, code.cross.double()), dim=1)
        p = l[:, 0].square()
        keep = p > 0
        u = l[keep, 1:] / l[keep, :1]
        u[:, : self.width] *= self.scale
        if not len(u) or not torch.isfinite(u).all():
            raise ValueError("Unrecoverable projections")
        return Components(
            code.marginal,
            p[keep],
            u.float(),
            smallest,
            separation,
        )


class SpectralPopulation(MomentBasis):
    def __init__(self, marginal, pc, width, d, device):
        self.marginal = marginal
        g, bins = marginal.centers.shape
        self.size = packed_size(g, bins, width, d)
        super().__init__(pc, width, d, device)

    def encode(self, x):
        u = self.project(x)
        return self.compress(u, u[:, self.width :], self.marginal.encode(x))

    def generate(self, components, n, gen):
        """Two paired outputs: initial ranks and one projection update."""
        ids = systematic(components.probabilities.cpu().numpy(), n, gen)
        jitter = gen.random((n, len(self.v)), dtype=np.float32)
        return self.assign(components, ids, jitter)

    def assign(self, components, ids, jitter):
        n = len(ids)
        u = components.scores[torch.as_tensor(ids, device=self.device)]
        z = u @ self.v.T + self.loc
        grid = torch.arange(n, device=self.device, dtype=z.dtype).unsqueeze(1)
        quantiles = (torch.as_tensor(jitter, device=self.device) + grid) / n
        columns = self.marginal.draw(components.marginal, quantiles).sort(dim=0).values
        y = match_columns(columns, z)
        revised = y + (u - (y - self.loc) @ self.v) @ self.v.T
        return {"initial": y, "corrected": match_columns(columns, revised)}

    def decode(self, code, n, seed):
        return self.generate(self.recover(code), n, np.random.default_rng(seed))[
            "corrected"
        ]
