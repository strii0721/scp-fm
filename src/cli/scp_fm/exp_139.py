"""Build a separate velocity for every selected endpoint size."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.screens import partition
from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.psi import CompactFlow

root = Path("../scp-fm/outputs/exp_137")
out = root.parent / "exp_139"
keys = ["chi", "2k", "3k", "4k", "5k", "6k"]


def refit(parent, train, spec):
    return CompactFlow.refit(
        parent,
        train,
        **{k: spec[k] for k in ("layout", "order", "strategy", "enforce")},
    )


def build(panel):
    start = time.perf_counter()
    parent = LocalFlow.load(root / panel / "model")
    train = dict(np.load(root / panel / "training.npz"))
    spec = json.loads((root.parent / "exp_138/selection.json").read_text())["best"]
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    bg, _, idx, _, g = partition(panel, "train")
    x = bg[np.random.default_rng(13900).integers(len(bg), size=128)]
    report = {}
    for k in keys:
        m = refit(parent, train, spec[k])
        p = d / k
        m.save(p)
        z = m.encode(x)
        u = CompactFlow.load(p)
        v = m.coordinates(z)
        a, b = u.prepare(g[idx[:4]])
        ctx = a[0], b[0]
        y = u.transport(v, ctx)
        np.testing.assert_array_equal(y, m.transport(v, ctx))
        np.testing.assert_allclose(y, u.path(v, ctx)[-1], atol=1e-6)
        np.testing.assert_allclose(z, u.from_coordinates(v), atol=1e-5)
        pop = u.decode(y, 43)
        np.testing.assert_array_equal(pop, m.predict(x, g[idx[0]], 43)[0])
        if k == "chi":
            np.testing.assert_array_equal(v, parent.coordinates(parent.encode(x)))
            np.testing.assert_array_equal(pop, parent.predict(x, g[idx[0]], 43)[0])
        report[k] = dict(
            width=m.width,
            bytes=sum(a.stat().st_size for a in p.glob("*.npz")),
            cache_bytes=(
                m.field.codec.model.codec.correction.nbytes if spec[k]["enforce"] else 0
            ),
        )
        print(panel, k, report[k], round(time.perf_counter() - start, 1))
    (d / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    for panel in sys.argv[1:] or [*panels, "H1"]:
        build(panel)
