"""Matched budgets for a short response subspace and positive preconditioning."""

import json
import sys

import numpy as np

from src.cli.scp_fm.exp_195 import (
    change,
    check,
    panels,
    partition,
    profile,
    profiles,
    root,
)
from src.cli.scp_fm.exp_195 import load as origin_load
from src.cli.scp_fm.exp_195 import out as original
from src.nn.pop_fm.beta.compact.metric import bank
from src.nn.scp_fm.augmented import AugmentedFlow
from src.nn.scp_fm.fit_population import measurements

out = root.parent / "exp_202"
budgets = [1280, 1792, 2304, 2816, 3328, 3840, 4320, 5376]
configs = {"base": None, "top16": None, **{f"m{i}": i for i in budgets}}


def load(name, d):
    if name in ("base", "top16"):
        return origin_load(name, original / d.name)
    return AugmentedFlow.load(d / name)


def fit(panel):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    top = load("top16", d)
    b = top.field.codec.model.codec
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
    assert b.extra.shape[1] == 16
    for name, width in configs.items():
        if not width or name in audit:
            continue
        c = measurements(b, cost, width)
        parent = change(prof, c)
        m0 = AugmentedFlow.fit_from(parent, tr, p, top.chart.op.curve)
        if width == 4320:
            np.testing.assert_array_equal(m0.encode(x), top.encode(x))
            np.testing.assert_array_equal(
                m0.predict(x, genes[idx[0]])[0], top.predict(x, genes[idx[0]])[0]
            )
        v = bank(c, c.take(tr["controls"]), m0.field.scale)[scale_key]
        m = AugmentedFlow.fit_from(parent, tr, p, top.chart.op.curve, multiplier=v)
        desc = check(m, d / name, x, genes[idx[0]])
        a = m.encode(x)
        y = m.coordinates(a)
        np.testing.assert_array_equal(a, m0.encode(x))
        np.testing.assert_allclose(y / v, m0.coordinates(a), atol=2e-6)
        merge = abs(a - (m.encode(x[:41]) * 41 + m.encode(x[41:]) * 87) / 128).max()
        err = abs(a - m.from_coordinates(y)).max()
        assert m.width == 758 + width and merge < 1e-4 and err < 5e-4
        desc.update(
            exact=c.exact,
            unobserved=len(genes) - c.limit,
            scale=scale_key,
            maximum=float(max(v)),
            minimum=float(min(v)),
            roundtrip=float(err),
            merge=float(merge),
        )
        print(panel, name, desc)
        audit[name] = desc
        record.write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        fit(panel)
