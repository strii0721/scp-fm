"""Evaluate budget-matched innovations through inverse and transport."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_216 import bank as batches
from src.cli.pop_fm.exp_216 import (
    forecast,
    keys,
    panels,
    summary,
)
from src.cli.pop_fm.exp_216 import load as short
from src.cli.pop_fm.exp_226 import out as ref
from src.cli.scp_fm.exp_202 import (
    change,
    check,
    original,
    partition,
    profile,
    profiles,
    root,
)
from src.cli.scp_fm.exp_219 import arms as contrasts
from src.cli.scp_fm.exp_219 import result
from src.nn.pop_fm.beta.compact.coverage import designs, fit_basis
from src.nn.pop_fm.beta.compact.metric import bank
from src.nn.scp_fm.augmented import AugmentedFlow
from src.nn.scp_fm.fit_population import measurements

out = root.parent / "exp_227"
design = ["base", "standard48", "plus96"]
configs = {
    k + ("_" + op if op != "base" else ""): (k, op) for k in keys for op in design
}


def load(name, d):
    k, op = configs[name]
    return short(k, d.name) if op == "base" else AugmentedFlow.load(d / name)


def fit(panel):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    tr = dict(np.load(root / panel / "training.npz"))
    prof = profile("comp5158", profiles / panel)
    p = dict(np.load(profiles / panel / "table_composition.npz"))
    cost = np.load(original / panel / "cost_16.npy")
    scale_key = json.loads((root.parent / "exp_191" / "decision.json").read_text())[
        "chosen"
    ]
    bg, _, idx, _, genes = partition(panel, "train", False)
    x = bg[np.random.default_rng([13700, 3, 1]).integers(len(bg), size=128)]
    record = d / "audit.json"
    audit = json.loads(record.read_text()) if record.exists() else {}
    assert json.loads((ref / "decision.json").read_text())["selected"] == design[-1]
    for name, (k, key) in configs.items():
        if key == "base" or name in audit:
            continue
        top = short(k, panel)
        b = top.field.codec.model.codec
        base, rank, _ = designs[key]
        size = int(k[1:]) + 16 - base - rank
        cur = measurements(b, cost, size)
        c = fit_basis(
            cur,
            tr["full"][:, :5],
            idx,
            tr["controls"],
            key,
            initial=b.extra if base == 16 else None,
        )
        parent = change(prof, c)
        m0 = AugmentedFlow.fit_from(parent, tr, p, top.chart.op.curve)
        v = bank(c, c.take(tr["controls"]), m0.field.scale)[scale_key]
        m = AugmentedFlow.fit_from(parent, tr, p, top.chart.op.curve, multiplier=v)
        desc = check(m, d / name, x, genes[idx[0]])
        a = m.encode(x)
        err = abs(a - m.from_coordinates(m.coordinates(a))).max()
        assert m.width == top.width and err < 5e-4
        desc.update(rank=rank + base, blocks=size, roundtrip=float(err), exact=c.exact)
        print(panel, name, desc, flush=True)
        audit[name] = desc
        record.write_text(json.dumps(audit, indent=2))


def measure(panel, out=out, configs=configs, load=load):
    d = out / panel
    f = np.load(batches / panel / "validation.npz")
    a = np.load(batches.parent / "exp_216" / panel / "inverse.npz")
    raw, src, names, idx = f["target"], f["source"], f["names"], f["idx"]
    losses = []
    metrics = []
    for name, (k, key) in configs.items():
        m = load(name, d)
        b = m.field.codec.model.codec
        g = len(m.genes)
        x = raw[..., :g]
        z = b.combine(x, raw[..., g : g + 1226])
        y = forecast(m, src, names)
        v = np.stack([summary(b, x, u, idx) for u in (z, y)], 1)
        # The sparse statistics use identical observations for all models.
        if key == "base":
            np.testing.assert_allclose(v, a["values"][:, keys.index(k), 0], atol=1e-5)
        t, _, _ = result(m, raw, src, idx, names)
        np.testing.assert_allclose(t[:, 7, 0, 0], v[:, 0, 0], atol=1e-5)
        np.testing.assert_allclose(t[:, 6, 0, 0], v[:, 1, 0], atol=1e-5)
        losses.append(t)
        metrics.append(v)
        print(panel, name, v.mean(0)[:, [0, 3, 10]].round(5), flush=True)
    np.savez(
        d / "comparison.npz",
        values=np.stack(metrics, 1),
        losses=np.stack(losses, 1),
        idx=idx,
        names=names,
        arms=list(configs),
        metrics=a["metrics"],
        contrasts=contrasts,
    )


def run(panel):
    fit(panel)
    measure(panel)


if __name__ == "__main__":
    with get_context("fork").Pool(int(os.getenv("WORKERS", 3))) as pool:
        pool.map(run, ["H1", *panels])
