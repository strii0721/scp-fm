"""A shared total latent budget split between group-specific distributions."""

import math

import numpy as np

from src.nn.adjusted_population import AdjustedPopulation
from src.nn.interval_code import fit_tables
from src.preprocess.pop_fm_preprocess import checksum


def rank_for_budget(genes, rank, bins, groups):
    budget = 2 * genes * bins + (rank + 1) * (rank + 2) // 2
    remaining = budget // groups - 2 * genes
    if remaining < 3:
        raise ValueError("Not enough room for a projected component")
    return min(rank, (math.isqrt(8 * remaining + 1) - 3) // 2)


def fit(cfg, basis, x, ids, labels, root):
    k = cfg["method"]["groups"]
    g, b = basis["centers"].shape
    rank = rank_for_budget(g, len(basis["variance"]), b, k)
    sizes = cfg["encoding"]["resolution"]
    fits = [fit_tables(x[ids[labels == i]], [1], sizes)[1] for i in range(k)]
    file = root / "conditional.npz"
    np.savez_compressed(file, **{t: np.stack([f[t] for f in fits]) for t in fits[0]})
    return {"rank": rank, "sha256": checksum(file)}


def experts(cfg, basis, info, arm, device, root):
    if arm not in ("reduced_iid", "reduced_stratified"):
        raise ValueError(arm)
    path = root / "conditional.npz"
    r = info["extra"]["rank"]
    if checksum(path) != info["extra"]["sha256"]:
        raise ValueError("Damaged training tables")
    v = basis["loadings"]
    vars_ = basis["variance"]
    residual = basis["residual"] + v[:, r:] ** 2 @ vars_[r:]
    common = {
        "residual": residual,
        "location": basis["location"],
        "loadings": v[:, :r],
        "variance": vars_[:r],
    }
    models = []
    with np.load(path, allow_pickle=False) as f:
        centers = f["centers"]
        templates = f["templates"]
        for c, t in zip(centers, templates, strict=True):
            models.append(
                AdjustedPopulation(
                    cfg, dict(common, centers=c, templates=t), "adjusted", device
                )
            )
    return models, arm == "reduced_stratified"
