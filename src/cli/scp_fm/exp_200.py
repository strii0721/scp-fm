"""Integrate independently calibrated population blocks under a shared conditional drift."""

import json
import sys
import time

import numpy as np

from src.cli.scp_fm.exp_199 import load, original, panels, profiles, root, unprojected
from src.cli.scp_fm.exp_199 import out as previous
from src.nn.scp_fm.fluctuations import Transport, training_pairs

out = root.parent / "exp_200"
variants = ["base", "translation", "blocks", "scalar", "diagonal", "matrix", "between"]


def plan():
    v = json.loads((previous / "decision.json").read_text())
    return dict(
        translation=v["common"],
        blocks=v["selected"],
        scalar="scalar_1.0",
        diagonal="diagonal_0.5",
        matrix="matrix25_0.5",
        between="diagonal_0.5",
    )


def fit(panel):
    m = load("base", original / panel)
    dest = out / panel
    dest.mkdir(exist_ok=True, parents=True)
    t = dict(np.load(root / panel / "training.npz"))
    f = np.load(profiles / panel / "table_composition.npz")
    x, y = training_pairs(m, t, f)
    ref = np.load(previous / panel / "pairs.npz")
    np.testing.assert_array_equal(x, ref["controls"])
    np.testing.assert_array_equal(y, ref["targets"])
    bad = unprojected(m, t, f)
    report = {}
    for key, rule in plan().items():
        start = time.perf_counter()
        op = Transport.fit(m, x, bad if key == "between" else y, rule)
        elapsed = time.perf_counter() - start
        op.save(dest / f"{key}.npz")
        v = Transport.load(dest / f"{key}.npz")
        c, d = m.prepare(m.genes[m.field.codec.model.train["idx"][:12]])
        drift = m.field.mean + c + d
        common = x[: len(drift)]
        goal = op.apply(common, drift)
        np.testing.assert_array_equal(goal, v.apply(common, drift))
        values = []
        for a, b, u in zip(common, drift, goal, strict=True):
            paths = [op.path(a, b, i) for i in (16, 64)]
            exact = op.path(a, b, 16, True)
            np.testing.assert_allclose(u, paths[0][-1], atol=1.0e-6)
            h = a.copy()
            for j in range(16):
                mid = h + op.velocity(h, j / 16, b) / 32
                h += op.velocity(mid, (j + 0.5) / 16, b) / 16
            np.testing.assert_allclose(h, paths[0][-1], atol=1.0e-7)
            values.append([np.linalg.norm(path[-1] - exact[-1]) for path in paths])
        yhat = op.apply(x, np.zeros_like(x))
        row = dict(
            width=op.width,
            seconds=elapsed,
            bytes=(dest / f"{key}.npz").stat().st_size,
            steps=16,
            calls=32,
            maximum=np.max(values, axis=0).tolist(),
            ratio=float(np.mean(yhat**2) / np.mean(y**2)),
        )
        report[key] = row
        print(panel, key, row)
    (dest / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        fit(panel)
