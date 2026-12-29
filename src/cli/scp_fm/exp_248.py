"""Profile geometry before and after integration on the same raw count summaries."""

import json
import sys

import numpy as np

from src.cli.pop_fm.exp_247 import out as previous
from src.cli.scp_fm.exp_211 import out as bootstrap
from src.cli.scp_fm.exp_230 import compare
from src.cli.scp_fm.exp_233 import load as original
from src.cli.scp_fm.exp_233 import (
    locations,
    partition,
    screens,
    train_seeds,
    verify,
)
from src.nn.pop_fm.beta.compact.ordered import coordinates, inverse
from src.nn.scp_fm.bootstrap_bank import coordinates as encode
from src.nn.scp_fm.ordered import OrderedFlow

out = previous.parent / "exp_248"
names = {"m2816": "sphere", "arcsine": "arcsine", "cdf": "cdf", "tangent": "tangent"}


def load(k, d):
    return OrderedFlow.load(d / k)


def audit(m, source, names):
    xs = encode(m, source)
    h, d = m.prepare(names)
    width = m.chart.profile.width
    scale = m.field.scale[-width:]
    center = m.field.center[-width:]

    def one(path):
        a = path[:, -width:]
        y = a / scale + center
        p = inverse(y, m.style, project=False).reshape(len(path), 4, 32)
        p = np.concatenate([p, 1 - p.sum(-1, keepdims=True)], -1)
        q = inverse(y, m.style)
        z = (coordinates(q, m.style) - center) * scale
        delta = np.linalg.norm(a - z, axis=1)
        negative = (-p).clip(0).sum((1, 2))
        return np.column_stack(
            [
                negative > 1e-7,
                negative,
                delta,
                delta / np.linalg.norm(a, axis=1).clip(1e-8),
            ]
        )

    return np.array(
        [
            [one(m.path(x, (v, w))) for x in rep]
            for v, w, rep in zip(h, d, xs, strict=True)
        ]
    )


def fit(panel):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    file = d / "fit.json"
    record = json.loads(file.read_text()) if file.exists() else {}
    seed = train_seeds[0]
    loc = locations(seed, panel)
    t = dict(np.load(loc["fit"] / "training.npz"))
    p = dict(np.load(loc["profiles"] / "table_composition.npz"))
    old = original("m2816", seed, panel)
    controls, _, idx, _, genes = partition(panel, "train", False)
    x = controls[np.random.default_rng([seed, 3, 1]).integers(len(controls), size=128)]
    a = old.encode(x)
    z = old.coordinates(a)
    f = old.targets(z)[0]
    y = old.decode(z)
    with np.load(bootstrap / panel / "validation.npz") as r:
        source = r["source"]
        labels = r["names"]
    for name, style in names.items():
        if name in record:
            continue
        m = OrderedFlow.rebuild(old, t, p, style)
        info, pred = verify(m, x, idx, genes, old if name == "m2816" else None)
        m.save(d / name)
        q = load(name, d)
        np.testing.assert_array_equal(q.predict(x, genes[idx[0]], 43)[0], pred)
        np.testing.assert_array_equal(q.encode(x), a)
        u = q.coordinates(a)
        np.testing.assert_array_equal(u[:-128], z[:-128])
        np.testing.assert_array_equal(q.targets(u)[0], f)
        info.update(width=m.width, integer_change=float(np.mean(q.decode(u) != y)))
        values = audit(q, source, labels)
        np.save(d / (name + "_audit.npy"), values)
        info.update(
            end=values[:, :, -1].mean((0, 1)).tolist(),
            interior=values[:, :, 1:-1].mean((0, 1, 2)).tolist(),
        )
        print(panel, name, info, flush=True)
        record[name] = info
        file.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    choice = json.loads((previous / "decision.json").read_text())["chosen"]
    assert choice in names.values()
    for s in screens:
        fit(s)
    if "fit" not in sys.argv:
        compare(out, names, load, ["m2816"], jobs=sys.argv[1:])
