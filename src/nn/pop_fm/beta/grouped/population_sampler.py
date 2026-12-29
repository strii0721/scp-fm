"""Fit and decode a finite mixture of learned expression distributions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.evaluation.pop_fm.reconstruction.pop_diagnosis import rng
from src.nn.pop_fm.beta.grouped.adjusted_population import AdjustedPopulation
from src.nn.pop_fm.beta.grouped.grouped_population import boundaries
from src.nn.pop_fm.beta.grouped.stratified_population import stratify
from src.nn.pop_fm.shared.sampling import systematic
from src.preprocess.pop_fm.cache import code_id, digest, exclusive
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save
from src.utils.io import read_json as read
from src.utils.modules import load_component


class GroupSampler:
    def __init__(self, cfg, basis, cuts, experts, device, stratified):
        self.cfg = cfg
        self.cuts = torch.as_tensor(cuts, dtype=torch.float32, device=device)
        self.v = torch.as_tensor(basis["loadings"], device=device)
        self.loc = torch.as_tensor(basis["location"], device=device)
        self.device = device
        self.experts = experts
        self.stratified = stratified
        if not len(experts) == len(self.cuts) + 1 or not torch.all(
            self.cuts.diff() > 0
        ):
            raise ValueError("Inconsistent groups")
        self.info = {
            "genes": len(self.v),
            "groups": len(experts),
            "stratified": bool(stratified),
            "size": sum(e.info["context"] + e.info["marginal"] for e in experts),
        }

    def encode(self, x):
        if x.ndim != 2 or not len(x) or x.shape[1] != len(self.v):
            raise ValueError("Expected nonempty [cells, genes]")
        f = (x - self.loc) @ self.v
        ids = torch.bucketize(torch.linalg.vector_norm(f, dim=1), self.cuts)
        m = x.new_zeros((len(self.experts), *self.experts[0].marginal.centers.shape, 2))
        j = x.new_zeros((len(self.experts), self.experts[0].info["context"]))
        for i, expert in enumerate(self.experts):
            subset = x[ids == i]
            if len(subset):
                a, b = expert.encode(subset)
                m[i] = a * (len(subset) / len(x))
                j[i] = b * (len(subset) / len(x))
        return m, j

    def decode(self, code, n, seed, r=0, j=0):
        m, joint = code
        if n < 1 or len(m) != len(self.experts) or len(joint) != len(m):
            raise ValueError("Invalid population size")
        weights = joint[:, 0]
        p = weights.double().clamp_min(0).cpu().numpy()
        if not np.isfinite(p).all() or p.sum() <= 0:
            raise ValueError("Missing group weights")
        group = rng(self.cfg, 40, seed, r, j)
        labels = (
            systematic(p, n, group)
            if self.stratified
            else group.choice(len(p), size=n, p=p / p.sum())
        )
        # Common random numbers across independent / finite-batch decoders.
        noise, base = self.experts[0].innovations(n, seed, r, j)
        out = torch.empty_like(noise)
        for i, expert in enumerate(self.experts):
            rows = np.flatnonzero(labels == i)
            if not len(rows):
                continue
            ids = torch.as_tensor(rows, device=self.device)
            marginal = m[i] / weights[i]
            scores = expert.factor_scores(
                marginal, joint[i] / weights[i], noise[ids], base[ids]
            )
            if self.stratified:
                e = rng(self.cfg, 42, seed, r, j, i).random(
                    tuple(scores.shape), dtype=np.float32
                )
                u = stratify(scores, torch.as_tensor(e, device=self.device))
            else:
                u = torch.special.ndtr(scores)
            out[ids] = expert.marginal.draw(marginal, u)
        return out


def full_experts(cfg, basis, k, device):
    model = AdjustedPopulation(cfg, basis, "adjusted", device)
    return [model] * k


def home(cfg):
    return Path("outputs") / cfg["runtime"]["exp_name"]


def checkpoint(cfg, arm, seed):
    return checksum(home(cfg) / "mixture.json")


def fingerprint(cfg, marker):
    module = load_component(cfg["method"]["module"])
    return digest(
        [
            marker["hash"],
            cfg,
            checksum(Path(module.__file__)),
            code_id(
                "nn/pop_fm/beta/grouped/population_sampler.py",
                "nn/pop_fm/shared/sampling.py",
                "nn/pop_fm/beta/grouped/grouped_population.py",
                "nn/pop_fm/beta/grouped/interval_moments.py",
                "nn/pop_fm/shared/interval_code.py",
                "nn/pop_fm/beta/grouped/adjusted_population.py",
                "nn/pop_fm/beta/grouped/gaussian_population.py",
                "nn/pop_fm/beta/grouped/stratified_population.py",
            ),
        ]
    )


@torch.inference_mode()
def prepare(cfg, data, basis, marker, device):
    root = home(cfg)
    file = root / "mixture.json"
    with exclusive(root / "mixture.lock"):
        sig = fingerprint(cfg, marker)
        if file.exists():
            if read(file)["signature"] != sig:
                raise ValueError("Changed mixture")
            return
        m = AdjustedPopulation(cfg, basis, "adjusted", device)
        k = cfg["method"]["groups"]
        ids = np.concatenate([data.train[t] for t in sorted(data.train)])
        vals = []
        for part in np.array_split(ids, max(len(data.train), 1)):
            x = torch.as_tensor(data.x[part], device=device)
            vals.append(
                torch.linalg.vector_norm((x - m.location) @ m.v, dim=1).cpu().numpy()
            )
        values = np.concatenate(vals)
        cuts = boundaries(values, k)
        labels = np.searchsorted(np.asarray(cuts, dtype="f4"), values)
        sizes = np.bincount(labels, minlength=k)
        if np.any(sizes == 0):
            raise ValueError("Empty training group")
        module = load_component(cfg["method"]["module"])
        extra = (
            module.fit(cfg, basis, data.x, ids, labels, root)
            if hasattr(module, "fit")
            else {}
        )
        meta = {
            "signature": sig,
            "basis": marker["hash"],
            "cuts": cuts,
            "counts": sizes.tolist(),
            "extra": extra,
        }
        atomic_json_save(meta, file)
        print("training group sizes", sizes, flush=True)


def create(cfg, basis, arm, seed, device):
    root = home(cfg)
    info = read(root / "mixture.json")
    module = load_component(cfg["method"]["module"])
    models, strat = module.experts(cfg, basis, info, arm, device, root)
    return GroupSampler(cfg, basis, info["cuts"], models, device, strat)
