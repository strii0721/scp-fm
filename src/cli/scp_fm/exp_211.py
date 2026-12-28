"""Prepare fresh training replicates and audit the shared latent interface."""

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.cli.scp_fm.exp_202 import load as short
from src.cli.scp_fm.exp_202 import out as compact
from src.cli.scp_fm.exp_202 import (
    panels,
    partition,
    root,
)
from src.cli.scp_fm.exp_206 import load as shape
from src.cli.scp_fm.exp_206 import out as cov
from src.nn.scp_fm.bootstrap_bank import coordinates, measured, pooled

out = root.parent / "exp_211"
arms = ["base", "top16", "m1280", "m2816", "m4320", "m5376", "p164", "p328"]


def load(k, panel):
    return shape(k, cov / panel) if k in ["p164", "p328"] else short(k, compact / panel)


def plan(panel, role, bg, start):
    a = np.load(root.parent / "exp_147" / panel / (role + ".npz"))
    ids, ref = a["src"], a["ref"]
    if role == "train":
        rng = np.random.default_rng(21100)
        ids = np.vstack([ids, rng.integers(len(bg), size=(4096 - len(ids), 128))])
        v = np.stack(
            [
                rng.integers(i, j, size=(64 - ref.shape[1], 128))
                for i, j in zip(start[:-1], start[1:], strict=True)
            ]
        )
        ref = np.concatenate([ref, v], axis=1)
        np.testing.assert_array_equal(ids[:1024], a["src"])
        np.testing.assert_array_equal(ref[:, :32], a["ref"])
    return ids, ref, a["names"]


def audit(panel, bg, x, indices, ref, source, target, role):
    rows = indices.reshape(-1, 128)
    ids = np.linspace(0, len(rows) - 1, 4, dtype=int)
    j = np.linspace(0, len(ref) - 1, 4, dtype=int)
    seq = np.arange(4)
    d = np.concatenate([source.reshape(-1, source.shape[-1])[ids], target[j, seq]])
    cells = [bg[row] for row in rows[ids]] + [x[row] for row in ref[j, seq]]
    r = {}
    for k in arms:
        m = load(k, panel)
        raw = measured(m, d)
        t = time.perf_counter()
        v = coordinates(m, d)
        sec = (time.perf_counter() - t) / len(v)
        t = time.perf_counter()
        old = np.stack([m.encode(a) for a in cells])
        true = np.stack([m.coordinates(w) for w in old])
        elapsed = (time.perf_counter() - t) / len(v)
        raw_err = abs(old - raw).max()
        flow_err = abs(v - true).max()
        err = abs(m.from_coordinates(v) - raw).max()
        print(panel, role, k, m.width, raw_err, flow_err, err)
        if raw_err > 3e-4 or flow_err > 2e-4 or err > 5.0e-4:
            raise ArithmeticError("Inconsistent pooled summaries")
        r[k] = dict(
            width=m.width,
            raw=float(raw_err),
            z=float(flow_err),
            roundtrip=float(err),
            seconds=elapsed,
            from_table=sec,
        )
    return r


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def run(panel, role, workers):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    dest = d / (role + ".npz")
    info = d / (role + ".json")
    m = load("top16", panel)
    bg, x, idx, sizes, genes = partition(panel, role, True)
    edges = np.r_[0, np.cumsum(sizes)]
    src, ref, names = plan(panel, role, bg, edges)
    np.testing.assert_array_equal(names, genes[idx])
    np.testing.assert_array_equal(m.genes, genes)
    if role == "train":
        np.testing.assert_array_equal(idx, m.field.codec.model.train["idx"])
    else:
        assert not set(idx) & set(m.field.codec.model.train["idx"])
    if dest.exists():
        r = np.load(dest)
        np.testing.assert_array_equal(r["src"], src)
        np.testing.assert_array_equal(r["ref"], ref)
        source, target = r["source"], r["target"]
    else:
        tic = time.perf_counter()
        z = pooled(m, bg, src.reshape(-1, 128), workers)
        source = z.reshape(*src.shape[:-1], z.shape[-1])
        print(panel, role, "controls", source.shape, time.perf_counter() - tic)

        def sample(i):
            start = edges[i]
            rows = x[start : edges[i + 1]]
            if i % 25 == 0:
                print(panel, role, i, time.perf_counter() - tic)
            return pooled(m, rows, ref[i] - start)

        target = np.empty((*ref.shape[:-1], z.shape[-1]), np.float32)
        with ThreadPoolExecutor(workers) as pool:
            for i, y in enumerate(pool.map(sample, range(len(idx)))):
                target[i] = y
        np.savez(
            dest,
            names=names,
            idx=idx,
            sizes=sizes,
            src=src,
            ref=ref,
            source=source,
            target=target,
        )
    stats = audit(panel, bg, x, src, ref, source, target, role)
    info.write_text(
        json.dumps(
            dict(
                source=digest(src),
                target=digest(ref),
                controls=source.shape,
                draws=target.shape,
                audit=stats,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        for role in ("train", "validation"):
            run(panel, role, int(os.getenv("WORKERS", 4)))
