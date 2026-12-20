"""Repeated-sampling distances, paired bootstrap and the fixed-count check."""

from __future__ import annotations

import numpy as np
import torch

from src.data.simulation import draw, fixed_pair
from src.utils.io import atomic_json_save


def distances(p):
    """Input shape (rounds, 4, features), ordered as minus 1,2 then plus 1,2."""

    def sq(i, j):
        diff = p[:, i].astype(np.float64) - p[:, j]
        return np.einsum("ij,ij->i", diff, diff)

    w = (sq(0, 1) + sq(2, 3)) / 2
    d = sum(sq(i, j) for i in (0, 1) for j in (2, 3)) / 4
    return np.column_stack([w, d])


def ratio(x):
    w, d = np.moveaxis(x.mean(axis=-2), -1, 0)
    return np.divide(d - w, w, out=np.full_like(w, np.nan), where=w > 0)


def interval(values):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None


def stats(x, indices):
    w, d = x.mean(0)
    r = float(ratio(x))
    boot = x[indices]
    return {
        "W": w,
        "D": d,
        "difference": d - w,
        "R": r if np.isfinite(r) else None,
        "W_95_range": np.quantile(x[:, 0], [0.025, 0.975]).tolist(),
        "D_95_range": np.quantile(x[:, 1], [0.025, 0.975]).tolist(),
        "fraction_D_gt_W": float((x[:, 1] > x[:, 0]).mean()),
        "difference_ci": interval((boot[..., 1] - boot[..., 0]).mean(1)),
        "R_ci": interval(ratio(boot)) if w > 0 else None,
    }


@torch.inference_mode()
def evaluate(model, data, cfg, seed, dest, device):
    spec, n = cfg["evaluation"], data.cells
    reps = spec["repeats"]
    source = "validation" if cfg["smoke"] else "test"
    low, high = data.spec[source]
    rng = np.random.default_rng([spec["seed"], seed, int(cfg["smoke"]), 91])
    idx = rng.integers(reps, size=(spec["bootstrap"], reps))
    arrays, report = {}, {}
    model.eval()

    def encode(x):
        t = torch.from_numpy(x).to(device)
        codes = [model.encode(batch).flatten(1).cpu() for batch in t.split(spec["batch_size"])]
        return torch.cat(codes).numpy()

    for name, left in [("test", low), ("null", high)]:
        eta = np.tile([left, left, high, high], reps)
        x = draw(data.case, eta, n, rng, data.spec["reference"])
        for key, p in [("model", encode(x)), ("raw", x.astype(np.float64).mean(1))]:
            wd = distances(p.reshape(reps, 4, -1))
            arrays[f"{name}_{key}"] = wd
            report[f"{name}_{key}"] = stats(wd, idx)
    if data.case == "state":
        pair = fixed_pair(n, data.spec["reference"])
        p = encode(pair).astype(np.float64)
        report["fixed"] = {
            "model": float(np.sum((p[0] - p[1]) ** 2)),
            "raw": float(np.sum(np.diff(pair.mean(1), axis=0) ** 2)),
        }
    np.savez_compressed(dest / "rounds.npz", **arrays)
    atomic_json_save(report, dest / "scores.json")
    return report["test_model"]["R"]
