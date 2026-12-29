"""Training-only fit shared by the two archived-protocol evaluations."""

from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.grouped.grouped_population import boundaries
from src.nn.pop_fm.beta.grouped.population_sampler import GroupSampler, full_experts
from src.nn.pop_fm.shared.interval_code import fit_tables
from src.nn.pop_fm.shared.projection import training_components
from src.preprocess.pop_fm.cache import code_id, digest, exclusive
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save
from src.utils.io import read_json as read


def fit_id(cfg, name):
    return digest(
        [
            name,
            cfg["dataset"],
            cfg["encoding"],
            code_id(
                "nn/pop_fm/shared/interval_code.py",
                "nn/pop_fm/shared/projection.py",
                "nn/pop_fm/beta/grouped/grouped_population.py",
                "nn/pop_fm/beta/grouped/fit_fixed_population.py",
                "data/pop_fm/fixed_population.py",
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
