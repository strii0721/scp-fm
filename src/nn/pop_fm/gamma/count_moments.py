"""Full count-space moments with signed support recovery; no source table at decode time."""
import math

import torch
from torch import nn


def diagonalize(family, steps=16):
    """Diagonalize commuting markers, then refine with parallel Jacobi angles."""
    _, q = torch.linalg.eigh(family[:, 0])
    eye = torch.eye(q.size(-1), dtype=q.dtype, device=q.device)
    for _ in range(steps):
        b = q[:, None].mT @ family @ q[:, None]
        d = b.diagonal(dim1=-2, dim2=-1)
        gap = d[..., :, None] - d[..., None, :]
        h = 4 * (gap * b).sum(1)
        f = (gap.square() - 4*b.square()).sum(1)
        a = (0.25 * torch.atan2(h, f)).triu(1)
        rot = a.mT - a
        size = rot.norm(dim=-2).amax(-1)
        if size.max() < 1e-10:
            break
        rot = rot * (0.5 * (0.6/size.clamp_min(0.6)))[:, None, None]
        q = q @ torch.linalg.solve(eye-rot, eye+rot)
    return q


class CountMoments(nn.Module):
    def __init__(self, genes, seed, width=192, markers=5, cap=128):
        super().__init__()
        rng = torch.Generator().manual_seed(int(seed))
        dims = width-1+markers
        self.genes, self.width, self.markers, self.cap = genes, width, markers, cap
        self.register_buffer('omega', torch.randn(genes, dims, generator=rng, dtype=torch.float64)
                             * (5 / math.sqrt(genes)))
        self.register_buffer('phase', 2*math.pi*torch.rand(dims, generator=rng, dtype=torch.float64)-math.pi)
        self.register_buffer('tri', torch.triu_indices(width, width))

    def encode(self, counts):
        x = counts.double()
        features = (x @ self.omega + self.phase).cos() * math.sqrt(2)
        one = torch.ones_like(features[..., :1])
        k = torch.cat([one, features[..., :self.width-1]], -1)
        tags = torch.cat([one, features[..., self.width-1:]], -1)
        cross = (k.mT @ x) / x.shape[1]
        grams = (k.mT[:, None] @ (tags.mT[..., None] * k[:, None])) / x.shape[1]
        i, j = self.tri
        return torch.cat([cross.flatten(1), grams[..., i, j].flatten(1)], 1)

    def recover(self, code):
        cut = self.genes*self.width
        cross = code[:, :cut].reshape(-1, self.width, self.genes)
        mats = code.new_zeros((len(code), self.markers+1, self.width, self.width))
        i, j = self.tri
        mats[..., i, j] = mats[..., j, i] = code[:, cut:].reshape(len(code), self.markers+1, -1)
        g = mats[:, 0]
        values, vectors = torch.linalg.eigh(g)
        ranks = (values > values[:, -1:]*1e-10).sum(-1).clamp_max(self.cap)
        if ranks.min() < 1:
            raise ValueError('No positive support')
        # Independently handle repeated rows: a single encoded support is enough.
        if not torch.all(ranks == ranks[0]):
            parts = [self.recover(row[None]) for row in code]
            return tuple(torch.cat(t) for t in zip(*parts))
        r = int(ranks[0])
        w = vectors[:, :, -r:] * values[:, None, -r:].rsqrt()
        family = w.mT[:, None] @ mats[:, 1:] @ w[:, None]
        q = diagonalize(0.5*(family + family.mT))
        t = q.mT @ w.mT
        root = (t @ g[:, :, :1]).squeeze(-1)
        if root.abs().min() < 1e-10:
            raise ValueError('Unidentifiable mass')
        # Flip arbitrary eigenvector signs before taking the positive square root.
        t = t * root.sign()[..., None]
        mass = root.square()
        mass = mass / mass.sum(1, keepdim=True)
        support = (t * mass.rsqrt()[..., None]) @ cross
        if not torch.isfinite(support).all():
            raise ValueError('Non-finite support')
        residual = (support - support.round()).abs().flatten(1).amax(1)
        condition = values[:, -1] / values[:, -r]
        cells = support.round().clamp_min(0)
        if r < self.cap:
            cells = torch.nn.functional.pad(cells, (0, 0, 0, self.cap-r))
            mass = torch.nn.functional.pad(mass, (0, self.cap-r))
        return cells, mass, ranks, condition, residual

    def decode(self, code, n, seed, audit=False):
        cells, mass, ranks, condition, residual = self.recover(code)
        gen = torch.Generator(device=code.device).manual_seed(int(seed))
        u = torch.rand(n, generator=gen, device=code.device, dtype=code.dtype)
        cdf = mass.cumsum(-1)
        cdf[:, -1] = 1.
        ix = torch.searchsorted(cdf, u.expand(len(code), -1).contiguous(), right=True)
        out = cells[torch.arange(len(code), device=code.device)[:, None], ix]
        if audit:
            return out, ranks, condition, residual
        return out
