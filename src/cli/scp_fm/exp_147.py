"""Draw training and development populations and verify exact conditional secants."""

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_143 import out as previous
from src.cli.scp_fm.screens import partition
from src.nn.sc_fm.exact import Exact, pooled
from src.nn.scp_fm.fit_local import aggregate
from src.nn.scp_fm.psi import AllocatedFlow

out = previous.parent / "exp_147"


def sample(m, x, ids, workers):
    b = m.field.codec.model
    ix = ids.reshape(-1, 128)

    def encode(v):
        z, h = aggregate(x[v], b.codec.basis, m.stats)
        return np.r_[b.cross.take(b.codec.take(z)), h]

    with ThreadPoolExecutor(workers) as pool:
        raw = np.stack(list(pool.map(encode, ix)))
    np.testing.assert_allclose(raw[0], m.encode(x[ix[0]]), atol=1e-5)
    return m.coordinates(raw).reshape(*ids.shape[:-1], m.width)


def draws(m, panel, role, dest, workers):
    tic = time.perf_counter()
    bg, x, idx, sizes, genes = partition(panel, role, True)
    if role == "train":
        np.testing.assert_array_equal(m.field.codec.model.train["idx"], idx)
    else:
        assert not set(m.field.codec.model.train["idx"]).intersection(idx)
    n = len(idx)
    repeats = 32 if role == "train" else 12
    rng = np.random.default_rng([14701, int(role == "train")])
    src = rng.integers(
        len(bg), size=(1024, 128) if role == "train" else (n, repeats, 128)
    )
    z = sample(m, bg, src, workers)
    print(role, "ntc", z.shape, round(time.perf_counter() - tic, 2))
    edges = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
    ids = np.stack(
        [
            rng.integers(i, j, size=(repeats, 128))
            for i, j in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    y = sample(m, x, ids, workers)
    np.savez(
        dest / (role + ".npz"),
        names=genes[idx],
        sizes=sizes,
        idx=idx,
        controls=z,
        targets=y,
        src=src,
        ref=ids,
    )
    print(role, "target", y.shape, round(time.perf_counter() - tic, 2))
    return dict(
        source=hashlib.sha256(src).hexdigest(),
        target=hashlib.sha256(ids).hexdigest(),
        rows=[z.size // m.width, y.size // m.width],
    )


def audit(m, dest):
    f = m.field
    ex = Exact.of(f)
    a, b = pooled(f.c0, f.c1)
    P = ex.forward
    np.testing.assert_allclose(P.T @ a @ P, np.eye(len(a)), atol=1e-9)
    np.testing.assert_allclose(P.T @ b @ P, np.diag(ex.ratio), atol=1e-9)
    op, tail = ex.linear(0.0, 1.0)
    matrix = op + np.eye(len(a))
    np.testing.assert_allclose(matrix.T @ a @ matrix, b, atol=1.0e-8)
    x = np.load(dest / "train.npz")["controls"][:96].astype(float)
    c, d = m.prepare(m.genes[np.resize(f.codec.model.train["idx"], len(x))])
    shift = f.mean + c + d
    t = time.perf_counter()
    z = ex.step(x, 0, 1, shift)
    cost = (time.perf_counter() - t) / len(x)
    diffs = []
    for j in range(1, 6):
        t = 0.5 - 2.0 ** (-j)
        h = 2.0 ** (-j)
        now = ex.step(x, 0, t, shift)
        mid = ex.step(now, t, h, shift)
        y = ex.step(mid, t + h, h, shift)
        ref = ex.step(now, t, 2 * h, shift)
        diffs.append(float(abs(y - ref).max()))
    errors = []
    for steps in [16, 64, 256]:
        v, w = f.operators("pooled", steps)
        q = x @ f.basis
        t = (q @ v[-1]) @ f.basis.T + w[-1] * (x - q @ f.basis.T) + shift
        err = np.linalg.norm(t - z, axis=1) / np.linalg.norm(z, axis=1)
        errors.append([steps, err.mean(), err.max()])
    assert max(diffs) < 1e-8 and errors[-1][-1] < 1.0e-5
    return dict(
        closure=diffs,
        timing=cost,
        errors=errors,
        width=m.width,
        ratio=[ex.ratio.min(), ex.ratio.max()],
        tail=tail + 1,
    )


def build(panel, workers):
    m = AllocatedFlow.load(previous / panel / "psi")
    p = out / panel
    p.mkdir(exist_ok=True, parents=True)
    report = {r: draws(m, panel, r, p, workers) for r in ["train", "validation"]}
    report["audit"] = audit(m, p)
    (p / "audit.json").write_text(json.dumps(report, indent=2))
    print(panel, report["audit"])


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        build(panel, int(os.getenv("WORKERS", "6")))
