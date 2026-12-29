"""Refit the three compact state sizes on the common count panel."""

import json
import os
import resource
import sys
import time

import numpy as np

from src.cli.pop_fm.exp_156 import inputs, training
from src.cli.pop_fm.exp_156 import out as old
from src.cli.scp_fm.exp_233 import budgets, verify
from src.nn.scp_fm import population_model as api
from src.nn.scp_fm.omega import OmegaFlow

out = old.parent / "exp_234"
arms = [f"m{k}" for k in budgets]


def load(name, k):
    return api.load_bundle(out / name / k)[0]


def run(i, meta, e, source, c, part):
    name = e["name"]
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    save = d / "fit.json"
    if save.exists():
        return
    start = time.perf_counter()

    def log(*values):
        print(name, round(time.perf_counter() - start, 2), *values, flush=True)

    bg, x, idx, sizes, genes = training(meta, source, c, part)
    original = old / name
    rows = np.load(original / "rows.npz")
    for key, v in zip(
        ["control", "fit", "idx", "sizes", "genes"],
        [bg.rows, x.rows, idx, sizes, genes],
        strict=True,
    ):
        np.testing.assert_array_equal(v, rows[key])
    assert genes[-1] == "__outside__" and max(idx) < len(genes) - 1
    reference = OmegaFlow.load(original / "g8_l128")
    log("verified", len(bg), len(x), len(idx))
    seed = 15600 + 10 * i
    info = {}
    models = api.fit_family(
        bg,
        x,
        idx,
        sizes,
        genes,
        budgets=budgets,
        workers=int(os.getenv("WORKERS", 3)),
        seed=seed,
        progress=log,
        keep=info,
        outside=True,
    )
    assert not np.intersect1d(info["encoder_rows"], info["evaluator_rows"]).size
    np.savez(d / "sampling.npz", **info)
    result = dict(
        seed=seed,
        targets=len(idx),
        control=len(bg),
        train=len(x),
        models={},
        seconds=time.perf_counter() - start,
    )
    for width, m in models.items():
        k = f"m{width}"
        np.testing.assert_array_equal(reference.codec.basis.axes, m.codec.basis.axes)
        np.testing.assert_array_equal(
            reference.codec.basis.center, m.codec.basis.center
        )
        assert len(m.chart.profile.center) == 6836
        v, y = verify(m, bg[:128], idx, genes)
        if not (d / k).exists():
            api.save_bundle(m, d / k)
        alt = load(name, k)
        np.testing.assert_array_equal(
            y, api.predict(alt, bg[:128], genes, genes[idx[0]], 43)[0]
        )
        v.update(
            width=m.width,
            bytes=sum(p.stat().st_size for p in (d / k).iterdir()),
            outside=float(np.mean(y[:, -1] / y.sum(1))),
        )
        result["models"][k] = v
        log(k, v)
    result.update(
        total_seconds=time.perf_counter() - start,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    save.write_text(json.dumps(result, indent=2))
    log("done")


if __name__ == "__main__":
    for params in inputs():
        if not sys.argv[1:] or str(params[0]) in sys.argv[1:]:
            run(*params)
