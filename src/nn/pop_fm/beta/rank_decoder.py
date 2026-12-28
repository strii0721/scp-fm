"""Two-part marginal quantiles and a conditional flow of randomized normal scores."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.nn.pop_fm.alpha.flow_decoder import ConditionalFlowDecoder


def quantile_moments(prob, knots):
    """Integrate the linear segments exactly, including the atom at zero."""
    lo, hi = knots[..., :-1], knots[..., 1:]
    return (
        prob * ((lo + hi) * 0.5).mean(-1),
        prob * ((lo.square() + lo * hi + hi.square()) / 3.0).mean(-1),
    )


def quantile_sample(uniform, prob, knots):
    """Pointwise inverse CDF. The uniforms of other generated cells are never consulted."""
    u = (1 - (1 - uniform) / prob[:, None].clamp_min(1e-7)).clamp(0, 1)
    bins = knots.shape[-1] - 1
    position = u * bins
    idx = position.long().clamp_max(bins - 1)
    table = knots.transpose(1, 2)
    left = table.gather(1, idx)
    right = table.gather(1, idx + 1)
    return torch.lerp(left, right, position - idx)


class Marginals(nn.Module):
    """Use train-only profiles as a prior. Only the encoded mean selects a profile."""

    def __init__(self, layout, cfg, features):
        super().__init__()
        self.layout = layout
        self.limit = cfg["max_expression"]
        self.temperature = cfg["profile_temperature"]
        self.n_context = cfg["context_dims"]
        self.register_buffer("selected", features["selected"].clone())
        self.register_buffer("means", features["means"].clone().clamp_min(1e-6))
        self.register_buffer("positive", features["positive"].clone().clamp(1e-5, 1 - 1e-5))
        # Predict multiplicative changes in positive knot increments.
        prior = features["knots"]
        inc = torch.diff(F.pad(prior, (1, 0)), dim=-1).clamp_min(1e-3)
        self.register_buffer("increments", inc.flatten(1))
        hidden = cfg["marginal_hidden"]
        self.context = nn.Sequential(
            nn.LayerNorm(layout.width),
            nn.Linear(layout.width, hidden * 2),
            nn.SiLU(),
            nn.Linear(hidden * 2, layout.genes * self.n_context),
        )
        self.net = nn.Sequential(
            nn.Linear(7 + self.n_context, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3 + cfg["quantile_segments"]),
        )
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=0.005)

    def forward(self, p, tokens):
        mean, z, m2, _ = self.layout.split(p)
        mean = mean.clamp(0, self.limit)
        with torch.autocast(p.device.type, enabled=False):
            # No cell-line annotations, test statistics or individual input cells.
            d = (mean.sqrt()[:, None] - self.means.sqrt()).square().mean(-1)
            weights = (-d / self.temperature).softmax(-1)
            base = weights @ self.means
            positive = weights @ self.positive
            increments = (weights @ self.increments).view(*mean.shape, -1)
            shifted = torch.log((mean + 0.005) / (base + 0.005))
            a = torch.zeros_like(mean).index_copy(1, self.selected, z)
            b = torch.zeros_like(mean).index_copy(1, self.selected, m2)
            predictors = torch.stack((mean, base, positive, shifted, a, b, mean - base), dim=2)
        ctx = self.context(tokens.mean(1)).reshape(*mean.shape, self.n_context)
        params = self.net(torch.cat([predictors, ctx], dim=-1)).float()
        with torch.autocast(p.device.type, enabled=False):
            # Shrink noisy input means toward a training estimate. A learned residual
            # accounts for changes not captured by the fixed baseline profile.
            gate = params[..., 0].sigmoid()
            loc = torch.lerp(base, mean, gate) * (0.5 * params[..., 1].tanh()).exp()
            rel = loc / base.clamp_min(1e-6)
            hazard = -torch.log1p(-positive) * rel * (1.5 * params[..., 2].tanh()).exp()
            prob = -torch.expm1(-hazard.clamp(1e-6, 13.0))
            knots = (increments * (2 * params[..., 3:].tanh()).exp()).cumsum(-1)
            knots = F.pad(knots, (1, 0))
            area = ((knots[..., 1:] + knots[..., :-1]) * 0.5).mean(-1)
            knots = (knots * (loc / (prob * area).clamp_min(1e-8)).unsqueeze(-1)).clamp_max(
                self.limit
            )
        return prob, knots


class RankDecoder(ConditionalFlowDecoder):
    def __init__(self, layout, cfg, features):
        super().__init__(
            layout.genes,
            layout.centers,
            layout.width,
            cfg["dec_model_dim"],
            cfg["dec_layers"],
            cfg["dec_heads"],
            cfg["dec_mlp_ratio"],
            param_mode="v_skip",
        )
        self.layout = layout
        n = layout.block + 2 * layout.extra
        self.by_gene = nn.Sequential(nn.LayerNorm(n), nn.Linear(n, layout.width))
        self.by_center = nn.Sequential(
            nn.LayerNorm(layout.width - n), nn.Linear(layout.width - n, layout.width)
        )
        self.marginal = Marginals(layout, cfg, features)
        self.register_buffer("scale", torch.ones(1, layout.centers + 1, layout.width))
        nn.init.zeros_(self.velocity_gate.bias)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.normal_(self.out_proj.weight, std=0.001)

    def condition(self, p):
        p = p / self.scale
        g = self.layout.block + 2 * self.layout.extra
        genes = self.by_gene(p[:, 1:, :g])
        centers = self.by_center(p[:, 1:, g:])
        tokens = torch.cat([p[:, :1], genes + centers], dim=1)
        return tokens, self.marginal(p, tokens)

    def forward(self, x_u, u, pop_emb):
        # For two independent standard normal endpoints E[r-z | x_u] has
        # this closed form. Learn departures from it under the same FM loss.
        v = super().forward(x_u, u, pop_emb)
        if u.ndim == 1:
            u = u[:, None]
        gaussian = (2 * u - 1) / (u.square() + (1 - u).square())
        return v + gaussian.unsqueeze(-1) * x_u

    def generate(self, noise, tokens, marginal, steps, method="heun"):
        """Differentiable during distributional training. No empirical batch matching."""
        if steps < 1 or method not in {"heun", "euler"}:
            raise ValueError("Invalid integration settings")
        x = noise
        for i in range(steps):
            t = x.new_full((x.shape[0],), i / steps)
            v = self(x, t, tokens)
            nxt = x + v / steps
            if method == "heun":
                v2 = self(nxt, t + 1 / steps, tokens)
                x = x + (v + v2) / (2 * steps)
            else:
                x = nxt
        return quantile_sample(torch.special.ndtr(x.float()), *marginal)

    @torch.no_grad()
    def sample(
        self, pop_emb, num_cells, num_steps=30, method="heun", clamp_nonneg=True, noise=None
    ):
        shape = (pop_emb.shape[0], num_cells, self.layout.genes)
        if noise is None:
            noise = torch.randn(shape, device=pop_emb.device)
        if tuple(noise.shape) != shape:
            raise ValueError("Unexpected noise shape")
        return self.generate(noise, *self.condition(pop_emb), num_steps, method)
