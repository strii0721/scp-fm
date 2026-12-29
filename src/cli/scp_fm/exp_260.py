"""Width sweep below the smallest matched replicate of 237."""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_230 import compare
from src.cli.scp_fm.exp_233 import load as reference
from src.cli.scp_fm.exp_233 import (
    locations,
    partition,
    screens,
    verify,
)
from src.cli.scp_fm.exp_233 import out as origin
from src.nn.scp_fm.augmented import AugmentedFlow
from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.composition import ProfileFlow
from src.nn.scp_fm.population_model import build_family

out = origin.parent / "exp_260"
budgets = (64, 256, 512, 768, 1024)
anchors = ["m1280", "m2816"]
keys = ["m" + str(j) for j in budgets] + anchors


def load(k, d):
    if k in anchors:
        return reference(k, 13700, d.name)
    return AugmentedFlow.load(d / k)


def coverage(m, idx):
    b = m.field.codec.model.codec
    ranks = np.zeros(len(b.avg), int)
    ranks[b.order[: len(b.ranks) * 64]] = np.repeat(b.ranks, 64)
    assert (ranks > 0).sum() == b.limit and ranks.sum() == 64 * (m.width - 758)
    return dict(
        span=int(b.limit),
        total=len(b.avg),
        selected=int((ranks[idx] > 0).sum()),
        rank=ranks[idx].tolist(),
        n=len(idx),
        exact=int(b.exact),
    )


def sweep(panel):
    tic = time.perf_counter()
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    record = d / "fit.json"
    if record.is_file():
        return
    seed = 13700
    data = locations(seed, panel)
    base = LocalFlow.load(data["fit"] / "model")
    tr = dict(np.load(data["fit"] / "training.npz"))
    pr = ProfileFlow.load(data["profiles"] / "comp5158").chart.profile
    with np.load(data["profiles"] / "table_composition.npz") as f:
        profiles = (pr, f["controls"], f["full"])
    bg, _, idx, _, genes = partition(panel, "train", False)
    x = bg[np.random.default_rng([seed, 3, 1]).integers(len(bg), size=128)]
    report = {}
    for width, m in build_family(base, tr, profiles, budgets):
        name = "m" + str(width)
        before = time.perf_counter()
        info, pred = verify(m, x, idx, genes)
        m.save(d / name)
        r = load(name, d)
        np.testing.assert_array_equal(pred, r.predict(x, genes[idx[0]], 43)[0])
        report[name] = dict(
            width=m.width, check=info, read=time.perf_counter() - before
        )
        print(panel, name, m.width, round(time.perf_counter() - tic, 1), flush=True)
    _, _, j, _, _ = partition(panel, "validation", False)
    for k in keys:
        m = load(k, d)
        report.setdefault(k, dict(width=m.width))["coverage"] = coverage(m, j)
    record.write_text(json.dumps(report, indent=2))
    print(panel, [(k, report[k]["coverage"]["selected"]) for k in keys], flush=True)


if __name__ == "__main__":
    with get_context("fork").Pool(min(3, int(os.getenv("WORKERS", 5)))) as pool:
        pool.map(sweep, screens)
    if "fit" not in sys.argv:
        compare(out, keys, load, anchors, jobs=sys.argv[1:])
