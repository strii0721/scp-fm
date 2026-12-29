"""Train-only population projections, matched conditional support and geometry tests."""

import json
import sys
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_090 import ctrl, inputs
from src.cli.scp_fm.score_091 import K, extra, measure, projection, score
from src.nn.pop_fm.beta.template import Template, expression
from src.nn.pop_fm.beta.cross_moments import Basis

out = Path("../scp-fm/outputs/exp_094")
banks = []
combos = list(product([16, 48], [0.5, 1.0], [1, 3]))
seeds = [17, 43, 89]


def prepare(fit=False):
    out.mkdir(exist_ok=True, parents=True)
    for i, _, e, _, c, p in inputs():
        if fit:
            import torch

            torch.set_num_threads(4)
            rng = np.random.default_rng([9400, i])
            ids = rng.choice(np.concatenate(list(p.fit.values())), 16384, replace=False)
            x = expression(c[ids])
            center = x.mean(0, dtype=float).astype("f")
            torch.manual_seed(9400 + i)
            _, s, q = torch.pca_lowrank(
                torch.from_numpy(x - center), q=72, center=False, niter=6
            )
            np.savez(
                out / f"basis_{i}.npz",
                center=center,
                axes=q.numpy()[:, :48],
                log_depth=np.log(c[ids].sum(1)).mean(),
                ids=ids,
                s=s.numpy(),
            )
            print("fit", i, e["name"], s[[0, 15, 47]].tolist())
        f = np.load(out / f"basis_{i}.npz")
        assert not np.intersect1d(
            f["ids"],
            np.concatenate(list(p.test.values()) + list(p.validation.values())),
        ).size
        basis = {
            k: Basis(
                f["center"],
                np.ascontiguousarray(f["axes"][:, :k]),
                float(f["log_depth"]),
            )
            for k in [16, 48]
        }
        points = projection(expression(c[p.fit[ctrl]]), p.statistics)
        centers, _ = kmeans2(points, 8, iter=25, minit="++", seed=9110 + i)
        limit = np.quantile(cdist(points, centers).min(1), 0.95)
        banks.append((c, p, basis, centers, limit))


def check(initial, final):
    assert np.all(final >= 0)
    assert np.array_equal(initial.sum(1), final.sum(1))
    assert np.array_equal(
        np.sort(initial[:, :-1], axis=0), np.sort(final[:, :-1], axis=0)
    )


def validation(args):
    i, idx, t = args
    c, p, basis, centers, limit = banks[i]
    rng = np.random.default_rng([9401, i, idx])
    x = c[rng.choice(p.validation[t], 128, replace=False)]
    a = c[rng.choice(p.fit[ctrl], 128, replace=False)]
    z = {k: b.encode(x) for k, b in basis.items()}
    init = Template(a, 17).decode(z[16][: basis[16].width])
    ref = measure(x, p.statistics, centers, limit)

    def metrics(y):
        return score(measure(y, p.statistics, centers, limit), ref, p.statistics)

    vals = [metrics(init)]
    for k, mix, s in combos:
        y, e = basis[k].refine(init, z[k], 17, s, mix, True)
        check(init, y)
        assert np.all(np.diff(e) <= 1e-8)
        vals.append(metrics(y))
    return vals


def validate():
    prepare(True)
    tasks = []
    for i, (_, p, *_) in enumerate(banks):
        names = sorted(set(p.validation) - {ctrl})
        pick = np.random.default_rng([9411, i]).permutation(names)[:18]
        tasks.extend((i, j, str(t)) for j, t in enumerate(pick))
    with get_context("fork").Pool(12) as pool:
        values = np.array(pool.map(validation, tasks))
    np.savez(out / "validation.npz", values=values, names=[t[2] for t in tasks])
    mean = values.mean(0)
    assert np.isfinite(mean).all()
    criterion = (mean[:, [1, 5, 8, 9]] / mean[0, [1, 5, 8, 9]]).mean(1)
    selected = combos[np.argmin(criterion[1:])]
    print("validation", selected, "baseline", mean[0].round(5))
    for c, s, v in zip(combos, criterion[1:], mean[1:], strict=True):
        print(c, round(s, 6), v.round(5))
    (out / "selection.json").write_text(
        json.dumps(
            dict(
                selected=selected,
                grid=combos,
                metrics=K + extra,
                averages=mean.tolist(),
                criterion=criterion.tolist(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        validate()
