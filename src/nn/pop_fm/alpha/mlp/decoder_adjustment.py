"""Freeze the exact population path of a joint Pop-FM checkpoint."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.nn.pop_fm.alpha.mlp.variant_009 import gaussian_mmd2
from src.nn.pop_fm.alpha.mlp.variant_019 import build, scdfm_mmd2
from src.preprocess.pop_fm.pop_fm_preprocess import checksum


class FixedPopulation(nn.Module):
    """Expose the same pre-noise context without silently decaying W_P in AdamW."""

    def __init__(self, joint):
        super().__init__()
        self.encoder = joint.encoder.requires_grad_(False).eval()
        decoder = joint.decoder
        self.gene_dim = decoder.gene_dim
        wp, wz = decoder.input.weight.split(
            (decoder.population_dim, self.gene_dim), dim=1
        )
        self.register_buffer("wp", wp.detach().clone())
        self.register_buffer("bp", decoder.input.bias.detach().clone())
        self.wz = nn.Parameter(wz.detach().clone())
        self.blocks = decoder.blocks
        self.output = decoder.output
        self.width = len(self.bp)
        self.register_buffer("scales", joint.scales, persistent=False)

    @torch.no_grad()
    def context(self, cells):
        p = self.encoder(cells)
        return F.linear(p.flatten(1), self.wp, self.bp)

    def emit(self, raw, h):
        return F.relu(raw)

    def forward(self, h, z):
        if (
            h.ndim != 2
            or z.ndim != 3
            or h.shape[0] != z.shape[0]
            or z.shape[2] != self.gene_dim
        ):
            raise ValueError("Expected one full population context and noise per group")
        x = h[:, None, :] + F.linear(z, self.wz)
        for block in self.blocks:
            x = x + block(x)
        # Keep small positive values and near-threshold activations in float32.
        with torch.autocast(device_type=x.device.type, enabled=False):
            raw = self.output[1](self.output[0](x.float()))
            return self.emit(raw, h.float())

    def joint_loss(self, y, x):
        if self.scales is None:
            return gaussian_mmd2(y, x)
        return scdfm_mmd2(y, x, self.scales)


def from_joint(cfg, source, loss, device, model_cls=FixedPopulation):
    scales = cfg["study"]["losses"][loss]
    spec = {**cfg, "variant": {**cfg["variant"], "scdfm_mmd_scales": scales}}
    joint = build(spec, cfg["gene_dim"], device)
    weights = Path(source) / "best.pt"
    joint.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model_cls(joint).to(device)


def prepare_schedule(spec, step):
    steps = spec["steps_per_epoch"] * spec["epochs"]
    warm = spec["warmup_steps"]
    if not (0 <= warm < steps and 1 <= step <= steps):
        raise ValueError("Invalid step")
    if step <= warm:
        return spec["lr"] * step / warm
    progress = (step - warm) / (steps - warm)
    floor = spec["min_lr_ratio"]
    return spec["lr"] * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def terms(model, blocks, gen, aux=None, amp=False):
    count = sum(map(len, blocks))
    total = auxiliary = 0.0
    for x in blocks:
        h = model.context(x)
        noise = torch.randn(x.shape, device=x.device, generator=gen)
        with torch.autocast(
            device_type=x.device.type, dtype=torch.bfloat16, enabled=amp
        ):
            y = model(h, noise)
        total = total + model.joint_loss(y, x) * (len(x) / count)
        if aux is not None:
            auxiliary = auxiliary + aux(y, x) * (len(x) / count)
    return total, auxiliary


def calibrate(model, train, cfg, aux, seed, device):
    if aux is None:
        return {"weight": 0.0, "ratios": []}
    spec = cfg["train"]
    # A disjoint, fixed stream of training draws. Never fit lambda on val/test.
    plan = train.plan(
        "fit",
        spec["validation_batches"],
        spec["batch_size"],
        [seed, 1, cfg["tuning"]["seed"]],
    )
    gen = torch.Generator(device=device).manual_seed(cfg["tuning"]["seed"] + seed)
    params = tuple(model.output[1].parameters())

    def magnitude(loss):
        gradients = torch.autograd.grad(loss, params, retain_graph=True)
        return torch.stack([t.square().sum() for t in gradients]).sum().sqrt().item()

    ratios = []
    for blocks, _ in train.batches(plan, device):
        a, b = terms(model, blocks, gen, aux, spec["bf16"])
        x, y = magnitude(a), magnitude(b)
        if min(x, y) <= 0 or not np.isfinite([x, y]).all():
            raise ValueError("Undefined loss balance")
        ratios.append(x / y)
    return {"weight": float(np.median(ratios)), "ratios": ratios}


def weights_id(source):
    return checksum(Path(source) / "best.pt")
