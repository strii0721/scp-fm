"""Train matched full mean, short and width-matched linear and nonlinear comparators."""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_141 import root
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.allocation.allocation import Allocated, allocation
from src.nn.scp_fm.comparisons import (
    Features,
    GlobalFlow,
    frequencies,
    pair_inverse,
    waves,
)
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_143"
previous = root.parent / "exp_141"
arms = ["full", "short", "linear", "wave_short", "wave"]


def collect(bg, x, sizes, train, basis, w, workers):
    seed = int(train["seed"])

    def meanpool(c):
        def features(i):
            y = c[i : i + 256]
            return waves(expression(pad(y)), np.log(y.sum(1, dtype=float)), basis, w)

        a = np.empty((len(c), 852), "f")
        with ThreadPoolExecutor(workers) as pool:
            for i, v in enumerate(pool.map(features, range(0, len(c), 256))):
                a[i * 256 : i * 256 + len(v)] = v
        return a

    z = meanpool(bg)
    controls = []
    for i in range(len(train["controls"])):
        rng = np.random.default_rng([seed, 3, i])
        controls.append(z[rng.integers(len(bg), size=128)].mean(0, dtype=float))
    z = meanpool(x)
    edges = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
    v = []
    for i, n in enumerate(sizes):
        y = z[edges[i] : edges[i + 1]]
        rng = np.random.default_rng([seed, 2, i])
        v.append(
            [y.mean(0, dtype=float)]
            + [
                y[rng.integers(len(y), size=128)].mean(0, dtype=float)
                for _ in range(train["full"].shape[1] - 1)
            ]
        )
    return dict(
        controls=np.stack(controls).astype("f"), targets=np.asarray(v, dtype="f")
    )


def build(panel, dest, m, train, cost, bg, x, idx, sizes, genes, workers, save=True):
    start = time.perf_counter()
    dest.mkdir(exist_ok=True, parents=True)
    if save:
        m.save(dest / "psi")
    b = m.field.codec.model.codec
    basis = b.basis
    w = frequencies(bg[train["factor_rows"][:2048]], basis)
    h = collect(bg, x, sizes, train, basis, w, workers)
    if save:
        np.savez(dest / "harmonics.npz", **h, w=w)
    raw = np.concatenate(
        [m.chart.cross.take(b.take(train["full"])), train["high"]], axis=-1
    )
    targets = m.coordinates(raw)[..., m.chart.j :]
    rank = int(b.ranks.sum()) + m.width - b.depth_index
    linear = Allocated.build(b, "blend", allocation(cost, rank, 0.9), True)
    # Recreate sorting from training controls; use the same posterior as psi.
    from dataclasses import replace

    linear = replace(linear, strategy=b.strategy)
    assert linear.depth_index == m.width and w.shape[1] * 2 == m.width - b.depth_index
    print(panel, "features", round(time.perf_counter() - start, 2))
    result = {}
    seed = int(train["seed"])
    c = bg[np.random.default_rng([seed, 3, 0]).integers(len(bg), size=128)]
    for key in arms:
        freq = {"wave": 426, "wave_short": 128}.get(key, 0)
        enc = Features(key, linear if key == "linear" else b, w[:, :freq], m)
        model, report = GlobalFlow.fit(enc, train, h, targets)
        raw = enc.encode(c)
        ref = enc.from_mean(train["controls"][0, : len(genes)], h["controls"][0])
        np.testing.assert_allclose(raw, ref, atol=1e-5)
        if key in ["linear", "wave"]:
            assert model.width == m.width
        model.save(dest / key)
        a = GlobalFlow.load(dest / key, m)
        ctx = tuple(v[0] for v in a.prepare(genes[idx[:2]]))
        z = model.coordinates(raw)
        y = model.transport(z, ctx)
        np.testing.assert_array_equal(y, a.transport(a.coordinates(raw), ctx))
        pred = a.decode(y, 89)
        np.testing.assert_array_equal(pred, model.decode(y, 89))
        assert pred.min() >= 0 and pred.sum(1).min() > 0
        report.update(
            width=model.width,
            extra_bytes=sum(f.stat().st_size for f in (dest / key).glob("*.npz")),
        )
        result[key] = report
        print(
            panel,
            key,
            model.width,
            report["ridge"],
            round(time.perf_counter() - start, 1),
        )
    (dest / "audit.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        dest = out / panel
        m = pair_inverse(AllocatedFlow.load(previous / panel / "mid"))
        train = dict(np.load(root / panel / "training.npz"))
        cost = np.load(previous / panel / "table.npy")
        build(
            panel,
            dest,
            m,
            train,
            cost,
            *partition(panel, "train", True),
            int(os.getenv("WORKERS", "8")),
        )
