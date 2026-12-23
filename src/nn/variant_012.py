"""EXP_012. Predict detection and positive expression at the last integration step."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.nn.flow_decoder import sinusoidal_time_embedding
from src.nn.pop_autoencoder import PopAutoencoder


class GatedPopulationFlow(PopAutoencoder):
    def __init__(self, gene_dim, model, steps, gate_seeds):
        # Construct the full EXP_002 model before drawing either additional projection.
        super().__init__(gene_dim, model)
        d = self.decoder
        if d.param_mode != "v_skip":
            raise ValueError("EXP_012 requires EXP_002's v_skip decoder")
        self.steps = steps
        self.gate_seeds = gate_seeds
        if (
            self.steps < 1
            or len(self.gate_seeds) != 2
            or len(set(self.gate_seeds)) != 2
        ):
            raise ValueError("Expected positive steps and two distinct gate seeds")
        d.detection_head = nn.Linear(d.model_dim, gene_dim)
        d.expression_head = nn.Linear(d.model_dim, gene_dim)

    def hidden(self, x_u, u, population):
        """Apply the v_skip trunk up to the shared state before output projection."""
        d = self.decoder
        t = d.time_mlp(sinusoidal_time_embedding(u, d.model_dim))
        h = d.x_in(d.x_norm(x_u)) + t
        mean = x_u.mean(dim=-1, keepdim=True)
        std = x_u.std(dim=-1, keepdim=True, correction=0)
        h = h + d.stats_in(torch.cat((mean, std), dim=-1))
        kv = d.pop_proj(population) + d.slot_pos
        for block in d.blocks:
            h = block(h, kv)
        return d.out_norm(h)

    def expression(self, h):
        return self.decoder.detection_head(h).float(), F.softplus(
            self.decoder.expression_head(h).float()
        )

    def losses(self, x, generator, counts=None):
        population = self.encoder(x)
        start = torch.randn(
            x.shape, dtype=x.dtype, device=x.device, generator=generator
        )
        u = torch.rand(x.shape[:2], dtype=x.dtype, device=x.device, generator=generator)
        state = (1 - u[..., None]) * start + u[..., None] * x
        h = self.hidden(state, u, population)
        velocity = self.decoder.out_proj(h) + self.decoder.velocity_gate(h) * state
        flow = F.mse_loss(velocity, x - start)
        logits, amount = self.expression(h)
        detected = (x > 0).float()
        gate = F.binary_cross_entropy_with_logits(logits, detected)
        # Average over all cells and genes, including the undetected positions.
        gate = gate + (detected * (amount - x).square()).mean()
        return flow + gate, self.encoder.orthogonality_loss()

    @torch.no_grad()
    def generate(self, x, noise, stream):
        if noise is None or x.shape != noise.shape:
            raise ValueError("Expected starting noise matching X")
        if not stream or stream[0] not in (0, 1):
            raise ValueError("Expected a validation or test stream")
        population = self.encoder(x)
        state = noise
        dt = 1 / self.steps
        time = torch.zeros(x.shape[:2], dtype=population.dtype, device=x.device)
        for step in range(self.steps - 1):
            v0 = self.decoder(state, time, population)
            time = torch.full_like(time, (step + 1) * dt)
            v1 = self.decoder(state + dt * v0, time, population)
            state = state + 0.5 * dt * (v0 + v1)

        # At 29/30 the gate replaces the final Heun step.
        logits, amount = self.expression(self.hidden(state, time, population))
        rng = np.random.default_rng([self.gate_seeds[stream[0]], *stream[1:]])
        uniform = torch.from_numpy(rng.random(x.shape, dtype=np.float32)).to(x.device)
        return {"pop": torch.where(uniform < logits.sigmoid(), amount, 0.0)}


def build(cfg, seed, device, data):
    if cfg["generation"]["method"] != "heun":
        raise ValueError("EXP_012 requires Heun integration")
    return GatedPopulationFlow(
        cfg["preprocess"]["expected_genes"],
        cfg["model"],
        cfg["generation"]["steps"],
        cfg["variant"]["gate_seeds"],
    ).to(device)
