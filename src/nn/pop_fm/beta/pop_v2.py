"""Learn to recover a fresh sample using only the input population matrix."""

from __future__ import annotations

import torch
from torch import nn

from src.nn.pop_fm.beta.pop_v2_encoder import Layout, MomentEncoder
from src.nn.pop_fm.beta.rank_decoder import RankDecoder, quantile_moments


def random_ranks(x, valid, noise):
    """Conditional uniform in [count_less/n, count_less_equal/n]. Keep gene identities fixed."""
    values = x.transpose(1, 2).contiguous()
    sorted_values = values.masked_fill(~valid[:, None], torch.inf).sort(dim=2).values
    lo = torch.searchsorted(sorted_values, values, out_int32=True).transpose(1, 2)
    hi = torch.searchsorted(sorted_values, values, right=True, out_int32=True).transpose(1, 2)
    ranks = (lo + noise * (hi - lo)) / valid.sum(1)[:, None, None]
    return ranks.masked_fill(~valid[:, :, None], 0.5)


def masked_mean(t, mask):
    return (t * mask[..., None]).sum(1) / mask.sum(1)[:, None]


def projected_mmd(x, y, valid, axes, thresholds, z_x, z_y):
    """Mean projected Gaussian kernel plus a degree-two kernel of standardized genes."""
    a, b = x @ axes, y @ axes

    def kernels(left, right, f, g):
        sq = (left[:, :, None, :] - right[:, None, :, :]).square()
        rbf = sum(torch.exp(-sq * (0.5 / w**2)).mean(-1) for w in thresholds) / len(thresholds)
        return rbf + ((f @ g.transpose(-1, -2)) / f.shape[-1]).square()

    def within(k, mask):
        n = mask.sum(-1)
        pairs = mask[:, None, :] & mask[:, :, None]
        total = k.masked_fill(~pairs, 0).sum((1, 2)) - (k.diagonal(dim1=1, dim2=2) * mask).sum(1)
        return total / (n * (n - 1))

    xx = within(kernels(a, a, z_x, z_x), torch.ones_like(x[:, :, 0], dtype=torch.bool))
    yy = within(kernels(b, b, z_y, z_y), valid)
    xy = (kernels(a, b, z_x, z_y).mean(1) * valid).sum(1) / valid.sum(1)
    return (xx + yy - 2 * xy).mean()


class PopulationV2(nn.Module):
    loss_names = ("velocity", "detection", "pinball", "mean", "second", "projected_mean", "mmd")

    def __init__(self, genes, cfg, method, features):
        super().__init__()
        layout = Layout.from_config(genes, cfg)
        # Initialize the same decoder before any method-specific layers.
        self.decoder = RankDecoder(layout, cfg, features)
        self.encoder = MomentEncoder(layout, cfg, features, method)
        self.register_buffer("components", features["components"].clone())
        self.register_buffer("std", features["variances"].clamp_min(0.01).sqrt())
        self.gene_dim = genes

    def encode(self, x):
        return self.encoder(x)

    @torch.no_grad()
    def reconstruct_from_population(
        self, x_pool, num_cells, num_steps=30, method="heun", clamp_nonneg=True, noise=None
    ):
        return self.decoder.sample(
            self.encoder(x_pool), num_cells, num_steps, method, clamp_nonneg, noise
        )

    def _mmd(self, tokens, distribution, targets, valid, lines, spec, rng):
        device, b = targets.device, targets.shape[0]
        noise = torch.randn((b, spec["mmd_samples"], self.gene_dim), generator=rng, device=device)
        generated = self.decoder.generate(noise, tokens, distribution, spec["mmd_heun_steps"])
        with torch.autocast(device.type, enabled=False):
            pc = self.components[lines]
            dirs = torch.randn(
                (b, pc.shape[1], spec["mmd_directions"]), device=device, generator=rng
            )
            axes = pc.transpose(1, 2) @ nn.functional.normalize(dirs, dim=1)
            select = self.decoder.marginal.selected

            def normalize(x):
                return (
                    (x - self.decoder.marginal.means[lines, None]) / self.std[lines, None]
                ).index_select(2, select)

            return projected_mmd(
                generated,
                targets,
                valid,
                axes,
                spec["mmd_bandwidths"],
                normalize(generated),
                normalize(targets),
            )

    def paired_losses(self, batch, generator, spec, include_mmd):
        x, lengths, lines = batch
        inputs, targets = x.unbind(1)
        b, n, g = inputs.shape
        valid = torch.arange(n, device=x.device) < lengths[:, None]
        population = self.encoder(inputs, lengths)
        tokens, (prob, knots) = self.decoder.condition(population)
        with torch.autocast(x.device.type, enabled=False):

            def rand(*shape):
                return torch.rand(shape, device=x.device, generator=generator)

            ranks = random_ranks(targets, valid, rand(b, n, g))
            scores = torch.special.ndtri(ranks.clamp(1e-6, 1 - 1e-6))
            z = torch.randn(scores.shape, device=x.device, generator=generator)
            t = rand(b, n)
            current = torch.lerp(z, scores, t.unsqueeze(-1))
            target_prob = masked_mean((targets > 0).float(), valid)
            detection = -(target_prob * prob.log() + (1 - target_prob) * torch.log1p(-prob)).mean()
            # Draw one knot per observation, an unbiased average of the interior
            # quantile losses without constructing a [batch, cells, genes, knots] array.
            bins = knots.shape[-1] - 1
            idx = torch.randint(1, bins, (b, n, g), generator=generator, device=x.device)
            error = targets - knots.transpose(1, 2).gather(1, idx)
            pin = error * (idx.float() / bins - (error < 0).float())
            use = (targets > 0) & valid[:, :, None]
            pinball = ((pin * use).sum((1, 2)) / use.sum((1, 2)).clamp_min(1)).mean()
            mean, second = quantile_moments(prob, knots)
            diff = mean - masked_mean(targets, valid)
            pc_diff = torch.bmm(self.components[lines], diff[..., None])
            losses = {
                "detection": detection,
                "pinball": pinball,
                "mean": (diff / self.std[lines]).square().mean(),
                "second": ((second - masked_mean(targets.square(), valid)) / self.std[lines])
                .square()
                .mean(),
                "projected_mean": pc_diff.square().mean(),
                "mmd": mean.new_zeros(()),
            }
        delta = self.decoder(current, t, tokens) - (scores - z)
        losses["velocity"] = masked_mean(delta.square(), valid).mean()
        if include_mmd:
            losses["mmd"] = self._mmd(tokens, (prob, knots), targets, valid, lines, spec, generator)
        parts = torch.stack([losses[k] for k in self.loss_names])
        return sum(losses[k] * spec[k] for k in self.loss_names), parts.detach()
