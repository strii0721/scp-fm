"""Condition the dependence on the frozen gamma decoder, replace its marginals."""

from pathlib import Path

import numpy as np
import torch

from src.cli.pop_diagnosis import read
from src.evaluation.pop_diagnosis import rng
from src.nn.decoder_adjustment import FixedPopulation, from_joint, weights_id
from src.nn.interval_code import Marginal


def source(cfg, arm, seed):
    return Path(cfg["study"]["root"]) / arm.split("_", 1)[1] / f"seed_{seed}"


def checkpoint(cfg, arm, seed):
    root = source(cfg, arm, seed)
    cp = read(root / "model.json")
    if (
        cp["seed"] != seed
        or cp["loss"] != arm.split("_", 1)[1]
        or cp["checkpoint"] != weights_id(root)
    ):
        raise ValueError("Wrong gamma checkpoint")
    return cp


class Scores(FixedPopulation):
    def emit(self, raw, h):
        return raw


def reorder(values, scores):
    if values.shape != scores.shape:
        raise ValueError("Wrong population")
    return torch.empty_like(values).scatter_(
        0, torch.argsort(scores, dim=0, stable=True), values.sort(dim=0).values
    )


class Ranked:
    def __init__(self, cfg, model, marginal, device):
        self.cfg = cfg
        self.model = model
        self.marginal = marginal
        self.device = device

    def encode(self, x):
        p = self.model.encoder(x[None])
        return (p, self.marginal.encode(x) if self.marginal else None)

    def decode(self, code, n, seed, r, j):
        p, stats = code
        h = torch.nn.functional.linear(p.flatten(1), self.model.wp, self.model.bp)
        noise = rng(self.cfg, 1, 1, seed, r, j).standard_normal(
            (1, n, self.model.gene_dim), dtype=np.float32
        )
        scores = self.model(h, torch.tensor(noise, device=self.device))[0]
        if self.marginal is None:
            return scores.relu()
        u = rng(self.cfg, 33, seed, r, j).random(scores.shape, dtype=np.float32)
        y = self.marginal.draw(stats, torch.tensor(u, device=self.device))
        return reorder(y, scores)


def create(cfg, basis, arm, seed, device):
    mode, loss = arm.split("_", 1)
    if mode not in ("raw", "rank"):
        raise ValueError(arm)
    net = from_joint(
        {**cfg, "gene_dim": len(basis["genes"])},
        source(cfg, arm, seed),
        loss,
        device,
        Scores,
    )
    marginal = Marginal.load(basis, device) if mode == "rank" else None
    return Ranked(cfg, net.requires_grad_(False).eval(), marginal, device)
