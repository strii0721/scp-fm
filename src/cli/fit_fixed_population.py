"""Training-only fit shared by the two archived-protocol evaluations."""

import math
from pathlib import Path

import numpy as np
import torch

from src.cli.pop_diagnosis import read
from src.cli.preprocess import code_id, digest, exclusive
from src.nn.grouped_population import boundaries
from src.nn.interval_code import fit_tables
from src.nn.population_sampler import GroupSampler, full_experts
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


@torch.inference_mode()
def training_components(x, pools, budget, device, block):
    """Stream blocks to bound GPU memory even with a very large control pool."""
    n, g = x.shape
    sum_x = torch.zeros(g, dtype=torch.float64, device=device)
    cov = torch.zeros(g, g, dtype=torch.float64, device=device)
    means = []
    pos = 0
    for ids in pools:
        total = torch.zeros_like(sum_x)
        for i in range(pos, pos + len(ids), block):
            y = torch.tensor(
                x[i : min(i + block, pos + len(ids))],
                device=device,
                dtype=torch.float64,
            )
            cov.addmm_(y.T, y)
            total += y.sum(0)
        pos += len(ids)
        means.append(total / math.sqrt(len(ids)))
        sum_x += total
    if pos != n:
        raise ValueError("Incomplete training pools")
    mu = torch.stack(means)
    cov.addmm_(mu.T, mu, alpha=-1.0)
    cov /= n
    r = min((math.isqrt(8 * budget + 1) - 3) // 2, g)
    values, v = torch.linalg.eigh(cov)
    vals = values[-r:].flip(0).clamp_min(0)
    v = v[:, -r:].flip(1)
    d = (cov.diag() - (v.square() * vals).sum(1)).clamp_min(0)
    location = (sum_x / n).float()
    lengths = []
    for i in range(0, n, block):
        h = (torch.as_tensor(x[i : i + block], device=device) - location) @ v.float()
        lengths.append(torch.linalg.vector_norm(h, dim=1).cpu().numpy())
    pc = {
        k: a.float().cpu().numpy()
        for k, a in {
            "location": location,
            "residual": d,
            "loadings": v,
            "variance": vals,
        }.items()
    }
    return pc, np.concatenate(lengths)


def fit_id(cfg, name):
    return digest(
        [
            name,
            cfg["dataset"],
            cfg["encoding"],
            code_id(
                "nn/interval_code.py",
                "nn/grouped_population.py",
                "cli/fit_fixed_population.py",
                "data/fixed_population.py",
            ),
        ]
    )


def fitted(cfg, data, device):
    enc = cfg["encoding"]
    root = Path(enc["shared"]) / data.name
    identity = fit_id(cfg, data.name)
    meta = root / "mixture.json"
    path = root / "basis.npz"
    with exclusive(root / "fit.lock"):
        if not meta.exists():
            pools = [data.pools[k] for k in sorted(data.pools)]
            ids = np.concatenate(pools)
            if len(np.unique(ids)) != len(ids):
                raise ValueError("Overlapping training cells")
            print("Training cells", data.name, len(ids), flush=True)
            x = data.x[ids]
            (k,) = enc["marginal_sizes"]
            t = fit_tables(x, [k], enc["resolution"])[k]
            print("Fitted marginal dictionary", data.name, flush=True)
            pc, norm = training_components(
                x, pools, enc["context_budget"], device, enc["fit_block"]
            )
            cuts = boundaries(norm, enc["groups"])
            sizes = np.bincount(
                np.searchsorted(np.array(cuts, dtype="f4"), norm),
                minlength=enc["groups"],
            )
            if not sizes.min():
                raise ValueError("Empty group")
            np.savez_compressed(path, **t, **pc, genes=data.genes)
            atomic_json_save(
                {
                    "signature": identity,
                    "cuts": cuts,
                    "counts": sizes.tolist(),
                    "basis": checksum(path),
                    "fit_cells": len(x),
                },
                meta,
            )
        info = read(meta)
        if info["signature"] != identity or info["basis"] != checksum(path):
            raise ValueError("Wrong fit")
        with np.load(path, allow_pickle=False) as f:
            basis = dict(f)
    np.testing.assert_array_equal(basis["genes"], data.genes)
    experts = full_experts(cfg, basis, len(info["cuts"]) + 1, device)
    models = {
        n: GroupSampler(cfg, basis, info["cuts"], experts, device, n == "stratified")
        for n in ("stratified", "iid")
    }
    return models, info
