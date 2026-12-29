"""Refit encoding, velocity, readout and comparators using independent training seeds."""

import json
import os
import resource
import sys
import time

import numpy as np

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_137 import out as root
from src.cli.scp_fm.exp_143 import build as compare
from src.cli.scp_fm.exp_145 import build as cells
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.allocation.allocation import loss_table
from src.nn.scp_fm.additive import AdditiveFlow
from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.composition import ProfileFlow, profile_bank
from src.nn.scp_fm.fit_local import fit_local
from src.nn.scp_fm.fit_population import base_budget, measurements
from src.nn.scp_fm.omega import OmegaFlow
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_170"
train_seeds = (13700, 13731, 13767)


def locations(seed, panel):
    """Stable access to one full training replicate across all experiments."""
    if seed not in train_seeds or panel not in ["H1", *panels]:
        raise ValueError("Unknown replicate")
    if seed == train_seeds[0]:
        return {
            key: root.parent / f"exp_{i}" / panel
            for key, i in dict(
                fit=137,
                comparisons=143,
                cell=145,
                profiles=161,
                affine=164,
                allocation=141,
            ).items()
        }
    d = out / str(seed) / panel
    return dict(
        fit=d,
        comparisons=d / "comparisons",
        cell=d / "cell",
        profiles=d / "profiles",
        affine=d / "profiles",
        allocation=d,
    )


def check(m, path, x, name):
    m.save(path)
    alt = type(m).load(path)
    z = m.coordinates(m.encode(x))
    y, z0, z1 = m.predict(x, name, seed=43)
    np.testing.assert_array_equal(alt.coordinates(alt.encode(x)), z)
    np.testing.assert_array_equal(z, z0)
    np.testing.assert_array_equal(y, alt.decode(z1, 43))
    ctx = tuple(v[0] for v in alt.prepare([name]))
    v = alt.path(z0, ctx)
    np.testing.assert_allclose(v[-1], z1, atol=2e-6)
    assert y.min() >= 0 and y.dtype.kind in "iu" and y.sum(1).min() > 0
    t = m.encode(x)
    err = float(abs(m.encode(x[::-1]) - t).max())
    additive = float(
        abs((m.encode(x[:29]) * 29 + m.encode(x[29:]) * 99) / 128 - t).max()
    )
    if max(err, additive) > 3e-4:
        raise ArithmeticError("Non-additive encoder")
    return dict(
        width=len(z),
        permutation=err,
        merge=additive,
        params_bytes=sum(a.stat().st_size for a in path.glob("*.npz")),
    )


def main(seed, panel, workers):
    if seed == 13700:
        raise ValueError("The original training replicate is frozen")
    path = locations(seed, panel)
    start = time.perf_counter()

    def log(*args):
        print(seed, panel, round(time.perf_counter() - start, 2), *args, flush=True)

    d = path["fit"]
    if (d / "report.json").exists():
        log("finished previously")
        return
    d.mkdir(exist_ok=True, parents=True)
    with np.load(root / panel / "training.npz") as baseline:
        e = baseline["evaluator_rows"]
    bg, x, idx, sizes, genes = partition(panel, "train", True)
    log("train", len(bg), len(x), len(genes), len(sizes))
    train = {}
    report = dict(seed=seed, panel=panel)
    if (d / "training.npz").exists():
        train = dict(np.load(d / "training.npz"))
        parent = LocalFlow.load(d / "model")
        report.update(json.loads((d / "base.json").read_text()))
    else:
        parent = fit_local(
            bg,
            x,
            idx,
            sizes,
            genes,
            seed=seed,
            workers=workers,
            keep=train,
            evaluator_rows=e,
            budget=base_budget(len(genes)),
            progress=log,
        )
        report["fit_seconds"] = time.perf_counter() - start
        report["chi"] = check(parent, d / "model", bg[:128], genes[idx[0]])
        (d / "base.json").write_text(json.dumps(report, indent=2))
        np.savez(d / "replicate.npz", **train)
        (d / "replicate.npz").replace(d / "training.npz")
    np.testing.assert_array_equal(train["evaluator_rows"], e)
    assert (
        int(train["seed"]) == seed and not np.intersect1d(e, train["encoder_rows"]).size
    )
    b = parent.field.codec.model.codec
    tic = time.perf_counter()
    cost = loss_table(b, train["controls"], "blend")
    np.save(d / "table.npy", cost)
    psi = AllocatedFlow.with_codec(parent, train, measurements(b, cost, 4320))
    report["psi_seconds"] = time.perf_counter() - tic
    report["psi"] = check(psi, path["comparisons"] / "psi", bg[:128], genes[idx[0]])
    log("psi", report["psi"])
    tic = time.perf_counter()
    if not (path["comparisons"] / "audit.json").exists():
        compare(
            panel,
            path["comparisons"],
            psi,
            train,
            cost,
            bg,
            x,
            idx,
            sizes,
            genes,
            workers,
            save=True,
        )
    report["comparison_seconds"] = time.perf_counter() - tic
    log("comparisons")
    tic = time.perf_counter()
    p = path["profiles"]
    p.mkdir(exist_ok=True)
    source = OmegaFlow.fit_from(psi, train, 8, 128)
    report["base5030"] = check(source, p / "base5030", bg[:128], genes[idx[0]])
    for mode, key in [("composition", "comp5158"), ("waves", "waves5158")]:
        bank = profile_bank(
            b.basis, bg, x, sizes, train, mode, workers=workers, seed=seed
        )
        tables = dict(controls=bank[1], full=bank[2])
        np.savez(p / f"table_{mode}.npz", **tables)
        m = ProfileFlow.fit_from(source, train, bank)
        report[key] = check(m, p / key, bg[:128], genes[idx[0]])
        test = bg[np.random.default_rng([seed, 3, 1]).integers(len(bg), size=128)]
        np.testing.assert_allclose(m.encode(test)[-128:], bank[1][1], atol=1e-6)
        f = AdditiveFlow.fit_from(m, train, tables, "affine")
        report[key + "_affine"] = check(
            f, p / (key + "_affine"), bg[:128], genes[idx[0]]
        )
        log(key, report[key])
    report["profile_seconds"] = time.perf_counter() - tic
    if not (path["cell"] / "audit.json").exists():
        cells(panel, workers, parent, train, path["cell"])
    report["rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    report["total_seconds"] = time.perf_counter() - start
    (d / "report.json").write_text(json.dumps(report, indent=2))
    log("complete")


if __name__ == "__main__":
    for seed in train_seeds[1:]:
        for panel in sys.argv[1:] or ["H1", *panels]:
            main(seed, panel, int(os.getenv("WORKERS", 6)))
