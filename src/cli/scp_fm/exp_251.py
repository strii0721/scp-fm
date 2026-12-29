"""Rebuild training resamples with each seed's own fitted measurements."""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.cli.scp_fm.exp_211 import digest, plan
from src.cli.scp_fm.exp_211 import out as original
from src.cli.scp_fm.exp_233 import load, partition, screens, train_seeds
from src.nn.scp_fm.bootstrap_bank import coordinates, measured, pooled

out = original.parent / "exp_251"


def bank(seed, panel, role="train"):
    if (
        seed not in train_seeds
        or panel not in screens
        or role not in ("train", "validation")
    ):
        raise ValueError("Expected registered development data")
    d = original if seed == train_seeds[0] else out / str(seed)
    return d / panel / (role + ".npz")


def build(m, bg, x, src, ref, edges, workers):
    a = pooled(m, bg, src.reshape(-1, 128), workers)
    b = np.empty((*ref.shape[:-1], a.shape[-1]), np.float32)

    def sample(i):
        j = edges[i]
        return pooled(m, x[j : edges[i + 1]], ref[i] - j)

    with ThreadPoolExecutor(workers) as pool:
        for i, v in enumerate(pool.map(sample, range(len(ref)))):
            b[i] = v
    return a.reshape(*src.shape[:-1], a.shape[-1]), b


def audit(m, sample, rows):
    a = np.stack([m.encode(x) for x in rows])
    y = np.stack([m.coordinates(v) for v in a])
    u = measured(m, sample)
    z = coordinates(m, sample)
    errors = np.array(
        [abs(q - r).max() for q, r in ((y, z), (a, u), (m.from_coordinates(z), a))]
    )
    if not np.all(errors < np.array([2e-4, 3e-4, 5e-4])):
        raise ArithmeticError(errors)
    return dict(width=m.width, errors=errors.tolist())


def run(seed, panel, role, workers):
    d = out / str(seed) / panel
    d.mkdir(parents=True, exist_ok=True)
    path = bank(seed, panel, role)
    summary = d / (role + ".json")
    if summary.exists() and path.exists():
        return
    tic = time.perf_counter()
    bg, x, idx, sizes, genes = partition(panel, role, True)
    edges = np.r_[0, np.cumsum(sizes)]
    src, ref, names = plan(panel, role, bg, edges)
    np.testing.assert_array_equal(names, genes[idx])
    f = np.load(bank(train_seeds[0], panel, role))
    for key, a in dict(names=names, src=src, ref=ref, idx=idx, sizes=sizes).items():
        np.testing.assert_array_equal(a, f[key])
    m = load("m2816", seed, panel)
    np.testing.assert_array_equal(genes, m.genes)
    fitted = m.field.codec.model.train["idx"]
    if role == "train":
        np.testing.assert_array_equal(fitted, idx)
    else:
        assert not set(idx) & set(fitted)
    if seed == train_seeds[0]:
        a, b = f["source"], f["target"]
    else:
        a, b = build(m, bg, x, src, ref, edges, workers)
    rng = np.random.default_rng(25100)
    ii = rng.choice(a.size // a.shape[-1], 8, replace=False)
    jj = rng.choice(len(idx), 8, replace=False)
    kk = rng.integers(ref.shape[1], size=8)
    cells = [bg[r] for r in src.reshape(-1, 128)[ii]] + [x[r] for r in ref[jj, kk]]
    q = np.vstack([a.reshape(-1, a.shape[-1])[ii], b[jj, kk]])
    report = {
        k: audit(load(k, seed, panel), q, cells) for k in ("m1280", "m2816", "m4320")
    }
    if seed != train_seeds[0]:
        temp = d / (role + "_tmp.npz")
        np.savez(
            temp,
            src=src,
            ref=ref,
            idx=idx,
            sizes=sizes,
            names=names,
            source=a,
            target=b,
        )
        temp.replace(path)
    info = dict(
        seed=seed,
        panel=panel,
        role=role,
        source=digest(src),
        target=digest(ref),
        audit=report,
        elapsed=time.perf_counter() - tic,
        inputs=list(a.shape),
        targets=list(b.shape),
    )
    summary.write_text(json.dumps(info, indent=2))
    print(seed, panel, role, a.shape, b.shape, round(info["elapsed"], 2), flush=True)


if __name__ == "__main__":
    for seed in train_seeds:
        for panel in sys.argv[1:] or screens:
            for role in ["train", "validation"]:
                run(seed, panel, role, int(os.getenv("WORKERS", 4)))
    print("checked replicates")
