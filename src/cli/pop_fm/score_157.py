"""Pool-conditional sampling law of additive codes and non-linear FM charts."""

import json
import os
from functools import partial
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_157 import assets, cfg, load_lines, out

pools = {}
sizes = (16, 32, 64, 128, 256, 512)


def decompose(y, pop):
    e = y.astype(float) - pop
    trace = e.var(axis=0, ddof=1).sum()
    mse = (e * e).sum() / len(y)
    raw = np.square(e.mean(axis=0)).sum()
    return dict(
        trace=float(trace),
        mse=float(mse),
        bias_norm=float(np.sqrt(raw)),
        bias2_u=float(raw - trace / len(y)),
    )


def stability(m, x, seed, repeats=192):
    """Fixed feature map, finite reference pool, shared draws across methods."""
    whole = m.encode(x).astype(float)
    cells = np.stack([m.encode(x[i : i + 1]) for i in range(len(x))])
    avg = cells.mean(axis=0, dtype=float)
    mismatch = abs(avg - whole).max()
    if mismatch > 5e-4:
        raise ArithmeticError("Population encoding is not additive within tolerance")
    trace = cells.var(axis=0, dtype=float).sum()
    origin = m.coordinates(whole.astype("f"))
    vals = []
    for replace in (False, True):
        for n in sizes:
            if not replace and n >= len(x):
                continue
            rng = np.random.default_rng([seed, n, int(replace)])
            ids = np.stack(
                [rng.choice(len(x), n, replace=replace) for _ in range(repeats)]
            )
            q = np.stack([cells[i].mean(axis=0, dtype=float) for i in ids])
            actual = m.encode(x[ids[0]])
            err = abs(actual - q[0]).max()
            if err > 5e-4:
                raise ArithmeticError("Sampled feature average mismatch")
            expected = trace / n * (1 if replace else (len(x) - n) / (len(x) - 1))
            vals.append(
                dict(
                    n=n,
                    replace=replace,
                    theory=expected,
                    err=float(err),
                    raw=decompose(q, whole),
                    fm=decompose(m.coordinates(q.astype("f")), origin),
                )
            )
    return dict(
        cells=len(x),
        seed=seed,
        dimensions=m.width,
        repeats=repeats,
        trace=trace,
        max_err=float(mismatch),
        results=vals,
    )


def job(item, out=out):
    li, role, name = item
    bank, c, part = pools[li]
    ctrl = cfg["preprocess"]["control_label"]
    x = c[getattr(part, role)[ctrl]]
    r = stability(bank[name], x, 15700 + 2 * li + int(role == "validation"))
    (out / f"sampling_{li}_{role}_{name}.json").write_text(json.dumps(r, indent=2))
    return item, r["cells"], r["max_err"]


def main(out=out, assets=assets):
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for li, line in enumerate(load_lines(cfg)):
        bank, c = assets(line)
        pools[li] = bank, c, line.part
        tasks.extend((li, role, k) for role in ["fit", "validation"] for k in bank)
    with get_context("fork").Pool(int(os.environ.get("WORKERS", 4))) as pool:
        for i in pool.imap_unordered(partial(job, out=out), tasks):
            print(i, flush=True)


if __name__ == "__main__":
    main()
