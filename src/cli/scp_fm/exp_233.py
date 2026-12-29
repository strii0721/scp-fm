"""Direct training on H1 and assembly on disjoint, cached training draws."""

import json
import os
import resource
import time
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_170 import (
    locations,
    panels,
    partition,
    train_seeds,
)
from src.cli.scp_fm.exp_170 import out as parent
from src.cli.scp_fm.exp_211 import load as earlier
from src.nn.scp_fm import population_model as api
from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.composition import ProfileFlow

out = parent.parent / "exp_233"
budgets = (1280, 2816, 4320)
keys = [f"m{b}" for b in budgets]
screens = ["H1", *panels]


def load(key, seed, panel):
    return api.load_bundle(out / str(seed) / panel / key)[0]


def verify(m, x, idx, genes, prior=None):
    target = genes[idx[0]]
    y, z, u = api.predict(m, x, genes, target, 43)
    raw = m.encode(x)
    merge = float(
        abs((m.encode(x[:31]) * 31 + m.encode(x[31:]) * 97) / 128 - raw).max()
    )
    diff = float(abs(m.from_coordinates(z) - raw).max())
    perm = float(abs(m.encode(x[::-1]) - raw).max())
    repeat = float(abs(m.encode(np.tile(x, (2, 1))) - raw).max())
    assert max(merge, diff, perm, repeat) < 3e-4
    assert y.min() >= 0 and y.sum(1).min() > 0 and y.dtype.kind in "iu"
    ctx = tuple(k[0] for k in m.prepare([target]))
    np.testing.assert_allclose(m.path(z, ctx)[-1], u, atol=2e-6)
    try:
        api.transport(m, z, "__nonexistent__")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected target rejection")
    replay = None
    if prior is not None:
        counts, a, b = prior.predict(x, target, 43)
        replay = dict(
            encode=float(abs(prior.encode(x) - raw).max()),
            source=float(abs(a - z).max()),
            endpoint=float(abs(b - u).max()),
            counts=float(np.mean(counts != y)),
        )
        print("replay", replay, flush=True)
        assert max(replay.values()) == 0.0
    return dict(
        merge=merge,
        repeat=repeat,
        roundtrip=diff,
        permutation=perm,
        blocks=list(map(len, m.chart.sections)),
        replay=replay,
    ), y


def run(task):
    seed, panel = task
    d = out / str(seed) / panel
    d.mkdir(exist_ok=True, parents=True)
    path = d / "report.json"
    if path.exists():
        return
    start = time.perf_counter()

    def log(*values):
        print(seed, panel, round(time.perf_counter() - start, 2), *values, flush=True)

    direct = seed == train_seeds[0] and panel == "H1"
    bg, x, idx, sizes, genes = partition(panel, "train", direct)
    loc = locations(seed, panel)
    cache = loc["fit"] / "training.npz"
    if direct:
        info = {}
        family = api.fit_family(
            bg,
            x,
            idx,
            sizes,
            genes,
            seed=seed,
            workers=4,
            budgets=budgets,
            progress=log,
            keep=info,
        )
        with np.load(cache) as z:
            for key in info:
                np.testing.assert_array_equal(info[key], z[key])
    else:
        base = LocalFlow.load(loc["fit"] / "model")
        np.testing.assert_array_equal(base.genes, genes)
        np.testing.assert_array_equal(base.field.codec.model.train["idx"], idx)
        train = dict(np.load(cache))
        info = {k: train[k] for k in ("encoder_rows", "evaluator_rows")}
        np.testing.assert_array_equal(train["sizes"], sizes)
        assert int(train["seed"]) == seed
        a = loc["profiles"]
        pr = ProfileFlow.load(a / "comp5158").chart.profile
        with np.load(a / "table_composition.npz") as f:
            profiles = (pr, f["controls"], f["full"])
        family = dict(api.build_family(base, train, profiles, budgets, progress=log))
    assert not np.intersect1d(info["encoder_rows"], info["evaluator_rows"]).size
    result = dict(direct=direct, seconds=time.perf_counter() - start, models={})
    group = bg[np.random.default_rng([seed, 3, 1]).integers(len(bg), size=128)]
    for width, m in family.items():
        k = f"m{width}"
        v, y = verify(
            m, group, idx, genes, earlier(k, panel) if seed == train_seeds[0] else None
        )
        if not (d / k).exists():
            api.save_bundle(m, d / k)
        alt, h = api.load_bundle(d / k)
        np.testing.assert_array_equal(
            y, api.predict(alt, group, genes, genes[idx[0]], 43)[0]
        )
        v.update(
            id=h, width=m.width, bytes=sum(r.stat().st_size for r in (d / k).iterdir())
        )
        result["models"][k] = v
        log(k, m.width, v["bytes"])
    result.update(
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        total_seconds=time.perf_counter() - start,
    )
    path.write_text(json.dumps(result, indent=2))
    log("done")


if __name__ == "__main__":
    tasks = [(s, p) for s in train_seeds for p in screens]
    with get_context("fork").Pool(
        int(os.getenv("WORKERS", 3)), maxtasksperchild=1
    ) as pool:
        pool.map(run, tasks, chunksize=1)
