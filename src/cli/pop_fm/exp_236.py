"""Real count round trips and empirical resampling on the shared historical panel."""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_158 import (
    METRICS,
    K,
    banks,
    extra,
    measure,
    prepare,
    root,
    score,
    score_batch,
    seeds,
)
from src.cli.pop_fm.exp_158 import out as previous
from src.cli.pop_fm.exp_234 import arms as keys
from src.cli.pop_fm.exp_234 import load, old
from src.cli.scp_fm.score_091 import projection

out = previous.parent / "exp_236"
net = []
targets = []
arms = [*keys, "empirical"]


def higher(u, stats):
    v = projection(u[0], stats).astype(float)
    v = (v - v.mean(0)) / v.std(0).clip(1e-7)
    return np.stack([(v**3).mean(0), (v**4).mean(0)])


def task(arg):
    li, r = arg
    c, p, _, centers, limit = banks[li]
    origin = np.load(previous / f"scores_{li}_{r}.npz")
    np.testing.assert_array_equal(origin["names"], sorted(p.test))
    rows = []
    for ci, t in enumerate(sorted(p.test)):
        left, right = p.draws[t][:, r]
        assert not np.intersect1d(left, right).size
        x = c[left]
        refs = [measure(q, p.statistics, centers, limit) for q in (x, c[right])]
        target = targets[li][ci]
        moments = [higher(u, p.statistics) for u in refs]
        native = {k: [] for k in arms}
        samples = {k: [] for k in arms}
        timer, paired, detail = [], [], []
        enc = []
        codes = {}
        for name, m in net[li].items():
            now = time.perf_counter()
            codes[name] = m.coordinates(m.encode(x))
            enc.append(time.perf_counter() - now)
        for seed in seeds:
            take = np.random.default_rng([9202, seed, li, ci, r]).integers(
                128, size=128
            )
            a, b, e = [], [], []
            for k in arms:
                now = time.perf_counter()
                y = net[li][k].decode(codes[k], seed) if k in net[li] else x
                a.append(time.perf_counter() - now)
                assert (
                    y.dtype.kind in "iu"
                    and y.shape == x.shape
                    and y.min() >= 0
                    and y.sum(1).min() > 0
                )
                z = (
                    measure(y, p.statistics, centers, limit)
                    if k != "empirical"
                    else refs[0]
                )
                samples[k].append(z[0][take])
                native[k].append(z[0])
                b.append([score(z, u, p.statistics) for u in refs])
                h = higher(z, p.statistics)
                e.append(
                    [
                        np.r_[
                            np.sqrt(((h - v) ** 2).mean(1)),
                            abs(z[1][target] - u[1][target]) if target >= 0 else np.nan,
                        ]
                        for v, u in zip(moments, refs, strict=True)
                    ]
                )
            timer.append(a)
            paired.append(b)
            detail.append(e)

        def evaluate(group):
            d = {k: np.stack(v) for k, v in group.items()}
            scores = []
            for u in refs:
                xt = np.stack([u[0]] * len(seeds))
                active = np.ptp(xt[:, :, p.statistics["selected"]], axis=1) > 0
                scored = score_batch(d, xt, p.statistics, active)
                scores.append(np.stack([scored[k] for k in arms], axis=1))
            return np.stack(scores, axis=2)

        rows.append((evaluate(native), evaluate(samples), paired, detail, timer, enc))
    names = ["native", "scores", "paired", "detail", "aux", "encode"]
    pack = {k: np.array(v) for k, v in zip(names, zip(*rows, strict=True), strict=True)}
    for k in ("scores", "paired"):
        np.testing.assert_allclose(
            pack[k][:, :, -1], origin[k][:, :, -1], rtol=1.0e-6, atol=1.0e-7
        )
    assert all(np.isfinite(v).all() for k, v in pack.items() if k != "detail")
    assert np.isfinite(pack["detail"][..., :2]).all()
    assert np.isfinite(pack["detail"][targets[li] >= 0, ..., -1]).all()
    path = out / f"scores_{li}_{r}.npz"
    tmp = path.with_name("tmp_" + path.name)
    np.savez(
        tmp, **pack, names=origin["names"], idx=targets[li], arms=arms, seeds=seeds
    )
    tmp.replace(path)
    return arg


def summary():
    result = dict(
        metrics=list(METRICS),
        paired_metrics=K + extra,
        arms=arms,
        tau=np.loadtxt(
            root / "shared/references/tau.csv", delimiter=",", skiprows=1
        ).tolist(),
    )
    data = [
        [dict(np.load(out / f"scores_{i}_{j}.npz")) for j in range(20)]
        for i in range(3)
    ]
    for k in ["native", "scores", "paired", "detail", "aux", "encode"]:
        values = [np.stack([f[k] for f in line]).mean(0) for line in data]
        s = [np.nanmean(v, axis=0 if k == "encode" else (0, 1)) for v in values]
        result[k] = np.mean(s, axis=0).tolist()
        print(k, np.array(result[k]).round(6))
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    out.mkdir(exist_ok=True, parents=True)
    prepare()
    meta = np.load(out.parent / "exp_091" / "test.npz")
    for li in range(3):
        name = next(
            f.parent.name
            for f in old.glob("*/audit.json")
            if json.loads(f.read_text())["index"] == li
        )
        net.append({k: load(name, k) for k in keys})
        keep = meta["line"] == li
        np.testing.assert_array_equal(meta["names"][keep], sorted(banks[li][1].test))
        targets.append(meta["idx"][keep])
    todo = [
        (i, r)
        for r in range(20)
        for i in range(3)
        if "--resume" not in sys.argv or not (out / f"scores_{i}_{r}.npz").exists()
    ]
    start = time.perf_counter()
    with get_context("fork").Pool(int(os.getenv("WORKERS", 6))) as pool:
        for i in pool.imap_unordered(task, todo):
            print("scored", i, round(time.perf_counter() - start, 2), flush=True)
    summary()
