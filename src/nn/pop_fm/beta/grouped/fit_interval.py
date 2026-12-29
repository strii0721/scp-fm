"""Fit normalization and shared distribution codes without test cells."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from src.nn.pop_fm.shared.interval_code import Marginal, fit_tables, select
from src.preprocess.pop_fm.cache import code_id, digest, exclusive
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save
from src.utils.io import read_json as read


def pc_basis(x, training, budget, device):
    # Within-condition variance is separated from mean changes between conditions.
    n = len(x)
    total = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float64, device=device)
    within = torch.zeros_like(total)
    sums = torch.zeros(x.shape[1], dtype=torch.float64, device=device)
    off = 0
    for rows in training:
        a = torch.tensor(x[off : off + len(rows)], device=device, dtype=torch.float64)
        off += len(rows)
        total.addmm_(a.T, a)
        sums += a.sum(0)
        a -= a.mean(0)
        within.addmm_(a.T, a)
    if off != n:
        raise ValueError("Wrong training count")
    overall = total / n - torch.outer(sums / n, sums / n)
    r = min(math.floor((math.sqrt(8 * budget + 1) - 3) / 2), x.shape[1])

    def basis(a):
        values, v = torch.linalg.eigh(a)
        return values[-r:].flip(0).clamp_min(0), v[:, -r:].flip(1)

    _, pc = basis(overall)
    cov = within / n
    eig, v = basis(cov)
    residual = (cov.diag() - (v.square() * eig).sum(1)).clamp_min(0)
    return {
        k: arr.float().cpu().numpy()
        for k, arr in {
            "components": pc,
            "loadings": v,
            "variance": eig,
            "residual": residual,
            "location": sums / n,
        }.items()
    }


def signature(cfg, data):
    return digest(
        [
            cfg["encoding"],
            data.plan,
            cfg["evaluation"]["components"],
            code_id("nn/pop_fm/shared/interval_code.py", "nn/pop_fm/beta/grouped/fit_interval.py"),
        ]
    )


def ensure(cfg, data, device):
    spec = cfg["encoding"]
    root = Path(spec["shared"])
    datafile = root / "basis.npz"
    with exclusive(root / "prepare.lock"):
        token = signature(cfg, data)
        if not (root / "dictionary.json").is_file():
            pools = [data.train[k] for k in sorted(data.train)]
            x = data.x[np.concatenate(pools)]
            if not len(data.valid) or len(data.valid) < 2:
                raise ValueError("Need a separate validation set")
            if not set(np.concatenate(pools)).isdisjoint(
                np.concatenate(
                    list(data.valid.values())
                    + list(data.test.values())
                    + [data.c1, data.c2]
                )
            ):
                raise ValueError("Training cells overlap evaluation")
            print("Training rows", x.shape, flush=True)
            tables = fit_tables(x, spec["marginal_sizes"], spec["resolution"])
            curves = {}
            for k, t in tables.items():
                model = Marginal.load(t, device)
                curves[k] = [
                    model.energy(torch.tensor(data.x[data.valid[key]], device=device))
                    for key in sorted(data.valid)
                ]
                print(k, np.mean(curves[k]), flush=True)
            chosen = select(curves)
            pc = pc_basis(x, pools, spec["context_budget"], device)
            np.savez_compressed(datafile, **pc, **tables[chosen], genes=data.genes)
            info = {
                "signature": token,
                "hash": checksum(datafile),
                "choice": int(chosen),
                "validation": sorted(data.valid),
                "energy": curves,
                "genes": len(data.genes),
                "rare": int(tables[chosen]["pooled"].sum()),
                "components": pc["loadings"].shape[1],
                "train_rows": len(x),
            }
            atomic_json_save(info, root / "dictionary.json")
        info = read(root / "dictionary.json")
        if info["signature"] != token or info["hash"] != checksum(datafile):
            raise RuntimeError("Shared dictionary mismatch")
    return info


def arrays(cfg, data):
    root = Path(cfg["encoding"]["shared"])
    mark = read(root / "dictionary.json")
    path = root / "basis.npz"
    if signature(cfg, data) != mark["signature"] or checksum(path) != mark["hash"]:
        raise ValueError("Invalid dictionary")
    with np.load(path) as block:
        np.testing.assert_array_equal(block["genes"], data.genes)
        return {k: block[k] for k in block.files}, mark
