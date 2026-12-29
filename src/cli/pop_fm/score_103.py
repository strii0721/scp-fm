"""Empirical reconstruction and a separate held-out-sample comparison."""

import json
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_090 import root
from src.cli.pop_fm.exp_094 import (
    K,
    Template,
    banks,
    check,
    ctrl,
    extra,
    measure,
    prepare,
    score,
    seeds,
)
from src.cli.pop_fm.exp_094 import out as original
from src.evaluation.pop_fm.refine_scores import METRICS, score_batch
from src.nn.pop_fm.beta.imputation import Readout
from src.nn.pop_fm.beta.imputation.integers import ConstrainedDecoder

out = original.parent / "exp_103"
models = []


class PanelDecoder(ConstrainedDecoder):
    def __init__(self, b, counts, seed):
        self.b = b
        self.template = Template(counts, seed)
        self.seed = seed


def job(arg):
    li, r = arg
    c, p, bases, centers, limit = banks[li]
    k, mix, sweeps = json.loads((original / "selection.json").read_text())["selected"]
    basis = bases[k]
    vals = []
    timer = []
    standard = []
    for ci, t in enumerate(sorted(p.test)):
        time.perf_counter()
        a, b = c[p.draws[t][0, r]], c[p.draws[t][1, r]]
        refs = [measure(h, p.statistics, centers, limit) for h in [a, b]]
        now = time.perf_counter()
        compact = models[li].take(basis.encode(a))
        assert len(compact) == 8062
        z = models[li].expand(compact)
        elapsed = time.perf_counter() - now
        groups = {"marginal": [], "joint": [], "empirical": []}
        per = []
        times = []
        for seed in seeds:
            rng = np.random.default_rng([9102, li, ci, r, seed])
            bank = c[rng.choice(p.fit[ctrl], 128, replace=False)]
            idx = np.random.default_rng([9202, seed, li, ci, r]).integers(128, size=128)
            mid = time.perf_counter()
            dec = PanelDecoder(basis, bank, seed)
            y = dec.template.decode(dec.feasible(z)[0])
            tm = time.perf_counter()
            h, err = basis.refine(y, z, seed, sweeps, mix, True)
            end = time.perf_counter()
            check(y, h)
            assert np.all(np.diff(err) <= 1e-7)
            times.append(
                [
                    elapsed,
                    tm - mid,
                    end - tm,
                    err[0],
                    err[-1],
                    np.mean(y[:, :-1] != h[:, :-1]),
                ]
            )
            row = []
            for label, counts in [("marginal", y), ("joint", h), ("empirical", a)]:
                m = measure(counts, p.statistics, centers, limit)
                groups[label].append(m[0][idx])
                row.append([score(m, u, p.statistics) for u in refs])
            per.append(row)
        output = {k: np.stack(v) for k, v in groups.items()}

        def compare(x):
            xt = np.stack([x] * len(seeds))
            good = np.ptp(xt[:, :, p.statistics["selected"]], axis=1) > 0
            d = score_batch(output, xt, p.statistics, good)
            return np.stack([d[l] for l in groups], axis=1)

        standard.append(np.stack([compare(u[0]) for u in refs], axis=2))
        vals.append(per)
        timer.append(times)
    np.savez(
        out / f"scores_{li}_{r}.npz",
        scores=standard,
        paired=vals,
        aux=timer,
        names=sorted(p.test),
        arms=list(groups),
    )
    return arg


def main():
    prepare()
    models.extend(Readout.load(out / f"readout_{i}.npz") for i in range(3))
    with get_context("fork").Pool(14) as pool:
        for item in pool.imap_unordered(
            job, [(i, r) for r in range(20) for i in range(3)]
        ):
            print("Scored", item)
    result = dict(
        metrics=list(METRICS),
        paired_metrics=K + extra,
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
    main()
