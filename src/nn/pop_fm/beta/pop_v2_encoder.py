"""Finite population features. Every matrix entry is a sample mean of a cellwise map."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, sqrt

import torch
from torch import nn
from torch.nn import functional as F

from src.nn.pop_fm.alpha.pop_encoder import _CellMLP


@dataclass(frozen=True)
class Layout:
    genes: int
    centers: int
    width: int
    selected: int
    axes: int

    @property
    def block(self):
        return ceil(self.genes / self.centers)

    @property
    def extra(self):
        return self.selected // self.centers

    @property
    def center_dims(self):
        return (1, self.axes, self.axes * (self.axes + 1) // 2, 3)

    @property
    def fields(self):
        return (self.block, self.extra, self.extra, *self.center_dims)

    @property
    def other(self):
        return self.width - 1 + (self.width - self.block) * self.centers

    @classmethod
    def from_config(cls, genes, cfg):
        shape = cls(
            genes,
            cfg["num_centers"],
            cfg["latent_dim"],
            cfg["selected_genes"],
            cfg["projection_dim"],
        )
        if shape.selected % shape.centers or sum(shape.fields) != shape.width:
            raise ValueError("Moment dimensions do not fill the population matrix")
        if not 1 <= cfg["active_centers"] <= shape.centers:
            raise ValueError("Invalid number of active centers")
        return shape

    def split(self, p):
        mean, zero, second, rest = p[:, 1:].split(
            (self.block, self.extra, self.extra, sum(self.center_dims)), dim=2
        )
        return mean.flatten(1)[:, : self.genes], zero.flatten(1), second.flatten(1), rest


class MomentEncoder(nn.Module):
    def __init__(self, layout, cfg, features, method):
        super().__init__()
        self.layout, self.method = layout, method
        self.num_centers, self.latent_dim = layout.centers, layout.width
        self.top = cfg["active_centers"]
        self.dense = False
        g, d, s = layout.genes, layout.width, layout.centers
        self.register_buffer("scale", torch.ones(1, s + 1, d))
        if method == "raw":
            return
        self.input_norm = nn.LayerNorm(g)
        if method == "nonlinear":
            self.phi = nn.Sequential(
                _CellMLP(g, cfg["nonlinear_hidden_dim"], layout.other, cfg["enc_layers"]), nn.SiLU()
            )
            return
        if method != "pop":
            raise ValueError(f"No such method: {method}")
        self.register_buffer("selected", features["selected"].clone())
        self.register_buffer("offset", features["means"].mean(0))
        self.register_buffer("basis", features["basis"].clone())
        self.register_buffer("tri", torch.triu_indices(layout.axes, layout.axes))
        hidden, layers = cfg["enc_hidden_dim"], cfg["enc_layers"]
        self.key_mlp = _CellMLP(g, hidden, d, layers)
        self.key_norm = nn.LayerNorm(d)
        self.value_mlp = _CellMLP(g, hidden, d - 1, layers)
        self.centers = nn.Parameter(nn.init.orthogonal_(torch.empty(s, d)))

    def assignments(self, normalized):
        key = self.key_norm(self.key_mlp(normalized))
        logits = F.linear(
            F.normalize(key.float(), dim=-1), F.normalize(self.centers, dim=-1)
        ) * sqrt(self.latent_dim)
        if self.dense and self.training:
            return logits.float().softmax(-1)
        best, indices = logits.float().topk(self.top, dim=-1)
        return torch.zeros_like(logits, dtype=torch.float32).scatter(-1, indices, best.softmax(-1))

    def matrix(self, x, weights):
        b = x.shape[0]
        q = self.layout

        def avg(t):
            return (t.float() * weights).sum(1)

        mean = F.pad(avg(x), (0, q.centers * q.block - q.genes)).view(b, q.centers, q.block)
        if self.method != "pop":
            h = (
                x.new_zeros((b, q.other))
                if self.method == "raw"
                else avg(self.phi(self.input_norm(x)))
            )
            glob, rest = h.split([q.width - 1, q.other - q.width + 1], dim=1)
            rows = torch.cat([mean, rest.reshape(b, q.centers, -1)], 2)
        else:
            xnorm = self.input_norm(x)
            glob = avg(self.value_mlp(xnorm))
            w = self.assignments(xnorm)
            with torch.autocast(x.device.type, enabled=False):
                xv = x.index_select(2, self.selected)
                zero = avg(xv == 0).view(b, q.centers, q.extra)
                second = avg(xv.square()).view(b, q.centers, q.extra)
                h = (x - self.offset) @ self.basis
                cross = h.index_select(2, self.tri[0]) * h.index_select(2, self.tri[1])
                totals = torch.stack(
                    (x.mean(-1), x.square().mean(-1), (x == 0).float().mean(-1)), dim=-1
                )
                u = torch.cat([torch.ones_like(h[..., :1]), h, cross, totals], dim=2)
                centers = (w * weights).transpose(1, 2) @ u
                rows = torch.cat([mean, zero, second, centers], 2)
        return torch.cat([F.pad(glob, (1, 0), value=1.0).unsqueeze(1), rows], dim=1)

    def forward(self, x, lengths=None):
        if x.shape[1] == 0:
            raise ValueError("Empty population")
        if lengths is None:
            weights = 1.0 / x.shape[1]
        else:
            mask = torch.arange(x.shape[1], device=x.device) < lengths[:, None]
            weights = (mask.float() / lengths[:, None]).unsqueeze(2)
        return self.matrix(x, weights) * self.scale

    @torch.no_grad()
    def set_scale(self, samples):
        """Estimate field RMS from fixed training draws, never from the current query."""

        def factor(t):
            return t.square().sum(dim=tuple(range(1, t.ndim))).mean().clamp_min(1e-12).rsqrt()

        self.scale.fill_(1.0)
        if self.method != "raw":
            self.scale[0, 0, 1:] = factor(samples[:, 0, 1:])
        for field, dest in zip(
            samples[:, 1:].split(self.layout.fields, 2),
            self.scale[:, 1:].split(self.layout.fields, 2),
            strict=True,
        ):
            if self.method != "raw" or dest.shape[-1] == self.layout.block:
                dest.fill_(factor(field))
        # A fixed zero in the tail of the mean vector has no units.
        idx = torch.arange(self.layout.centers * self.layout.block, device=samples.device)
        self.scale[0, 1:, : self.layout.block].masked_fill_(
            idx.view(self.layout.centers, -1) >= self.layout.genes, 1.0
        )
