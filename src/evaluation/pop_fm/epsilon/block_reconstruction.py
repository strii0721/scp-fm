"""Fit block dictionaries and compare fixed supports with independent samples."""

import numpy as np
import torch

from src.evaluation.pop_fm.epsilon import spectral_reconstruction as protocol
from src.evaluation.pop_fm.reconstruction.pop_diagnosis import rng
from src.nn.pop_fm.epsilon.block_population import (
    BlockPopulation,
    BlockTree,
    fit_dictionary,
)
from src.utils.io import atomic_json_save

ARMS = ("iid", "fixed")
FIXED = ("fixed",)


def fit_blocks(cfg, data, pc, li, home, device):
    opt = cfg["dictionary"]
    block = opt["genes_per_block"]
    width = cfg["dataset"]["cells"]
    selector = rng(cfg, 52, li)
    ids = np.array([selector.choice(data.pools[name]) for name in sorted(data.pools)])
    if len(ids) != len(np.unique(ids)) or np.isin(ids, data.inputs.input_ids).any():
        raise ValueError("Unexpected training rows")
    training = data.x[ids]
    print("Training profiles", len(training), "group size", block, flush=True)
    table = fit_dictionary(training.reshape(-1, block), opt["depth"])
    path = home / "dictionary.npz"
    np.savez_compressed(path, **table, selected=ids, genes=data.genes)
    tree = BlockTree.load(table, device)
    g = BlockPopulation(pc, width, tree, device)
    manifest = home / "dictionary.json"
    atomic_json_save(
        {
            "depth": opt["depth"],
            "block": block,
            "trained": int(np.count_nonzero(table["mass"])),
            "profiles": int(table["mass"].sum()),
            "width": width,
        },
        manifest,
    )
    return g, [path, manifest]


def inspection(g, z, x):
    """Compare saved and decoded categories after generation, for diagnostics only."""
    ids = g.project(x)[:, 0].argsort(stable=True)
    expected = g.tree.encode(x)[ids]
    actual = g.leaves(z)
    if expected.shape != actual.shape:
        return {"checkable": 0, "mismatch": -1, "blocks": expected.numel()}
    return {
        "checkable": 1,
        "mismatch": int(torch.count_nonzero(actual != expected)),
        "blocks": expected.numel(),
    }


def draw(cfg, g, z, n, seeds, li, j, r):
    support = g.support(z, n)
    ids = np.array([rng(cfg, 51, s, li, j, r).integers(n, size=n) for s in seeds])
    return {
        "fixed": support[None],
        "iid": support[torch.as_tensor(ids, device=support.device)],
    }


def evaluate(cfg, data, models, li, home, device):
    return protocol.evaluate_spectral(
        cfg,
        data,
        models,
        li,
        home,
        device,
        None,
        arms=ARMS,
        fixed=FIXED,
        draw=draw,
        build=fit_blocks,
        observe=inspection,
    )


def report(cfg, names, home, tau):
    return protocol.report(cfg, names, home, tau, arms=ARMS, fixed=FIXED)
