"""Paired empirical and disjoint population reconstruction using fixed count decoders."""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_090 import root
from src.cli.pop_fm.exp_094 import K, banks, extra, measure, prepare, score, seeds
from src.cli.pop_fm.exp_156 import models
from src.cli.pop_fm.exp_156 import out as fitted
from src.cli.pop_fm.score_103 import out as previous
from src.evaluation.pop_fm.refine_scores import METRICS, score_batch
from src.nn.scp_fm.omega import OmegaFlow
from src.nn.scp_fm.psi import AllocatedFlow

out = fitted.parent / "exp_158"
arms = models + ["empirical"]
net = []


def job(arg):
    li, r = arg
    c, p, _, centers, limit = banks[li]
    old = np.load(previous / f"scores_{li}_{r}.npz")
    np.testing.assert_array_equal(old["names"], sorted(p.test))
    q, paired, timer = [], [], []
    for ci, t in enumerate(sorted(p.test)):
        left, right = p.draws[t][:, r]
        assert not np.intersect1d(left, right).size
        a, b = c[left], c[right]
        refs = [measure(h, p.statistics, centers, limit) for h in [a, b]]
        codes = {}
        for name, m in net[li].items():
            v = m.encode(a)
            codes[name] = m.coordinates(v)
        groups = {k: [] for k in arms}
        per = []
        times = []
        for seed in seeds:
            idx = np.random.default_rng([9202, seed, li, ci, r]).integers(128, size=128)
            row = []
            durations = []
            for name in arms:
                now = time.monotonic()
                y = (
                    net[li][name].decode(codes[name], seed=seed)
                    if name in net[li]
                    else a
                )
                durations.append(time.monotonic() - now)
                assert (
                    y.dtype.kind in "iu"
                    and y.min() >= 0
                    and y.shape == a.shape
                    and y.sum(1).min() > 0
                )
                m = (
                    measure(y, p.statistics, centers, limit)
                    if name != "empirical"
                    else refs[0]
                )
                groups[name].append(m[0][idx])
                row.append([score(m, u, p.statistics) for u in refs])
            times.append(durations)
            per.append(row)
        output = {k: np.stack(v) for k, v in groups.items()}

        def compare(x):
            xt = np.stack([x] * len(seeds))
            good = np.ptp(xt[:, :, p.statistics["selected"]], axis=1) > 0
            d = score_batch(output, xt, p.statistics, good)
            return np.stack([d[k] for k in groups], axis=1)

        q.append(np.stack([compare(u[0]) for u in refs], axis=2))
        paired.append(per)
        timer.append(times)
    for label, val in [("scores", q), ("paired", paired)]:
        np.testing.assert_allclose(
            np.array(val)[:, :, -1], old[label][:, :, -1], rtol=1e-6, atol=1e-7
        )
    tmp = out / f"tmp_{li}_{r}.npz"
    np.savez(
        tmp,
        scores=q,
        paired=paired,
        aux=timer,
        names=sorted(p.test),
        arms=arms,
        seeds=seeds,
    )
    tmp.replace(out / f"scores_{li}_{r}.npz")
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
    raw = [
        [dict(np.load(out / f"scores_{i}_{r}.npz")) for r in range(20)]
        for i in range(3)
    ]
    for key in ("scores", "paired", "aux"):
        values = [np.stack([f[key] for f in line], axis=2) for line in raw]
        assert all(np.isfinite(v).all() for v in values)
        avg = np.mean([v.mean((0, 1, 2)) for v in values], axis=0)
        result[key] = avg.tolist()
        print(key, avg.round(6))
    (out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    out.mkdir(exist_ok=True, parents=True)
    prepare()
    for i in range(3):
        path = next(
            f.parent
            for f in fitted.glob("*/audit.json")
            if json.loads(f.read_text())["index"] == i
        )
        net.append(
            {
                k: (AllocatedFlow if k == "psi" else OmegaFlow).load(path / k)
                for k in models
            }
        )
    tasks = [
        (i, r)
        for r in range(20)
        for i in range(3)
        if "--resume" not in sys.argv or not (out / f"scores_{i}_{r}.npz").exists()
    ]
    start = time.monotonic()
    with get_context("fork").Pool(int(os.getenv("WORKERS", "7"))) as pool:
        for item in pool.imap_unordered(job, tasks):
            print("scored", item, round(time.monotonic() - start, 2), flush=True)
    summary()
