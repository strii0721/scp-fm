"""Which covariance observations reach the final flow predictions?"""

import json
import sys

import numpy as np

from src.cli.pop_fm.exp_205 import out as cv
from src.cli.pop_fm.exp_205 import select, training
from src.cli.scp_fm.exp_195 import (
    change,
    check,
    panels,
    partition,
    profile,
    profiles,
    root,
)
from src.cli.scp_fm.exp_195 import load as old
from src.cli.scp_fm.exp_195 import out as original
from src.nn.scp_fm.augmented import AugmentedFlow
from src.nn.scp_fm.cross_projection import ProjectedFlow, with_cross

out = root.parent / "exp_206"
configs = {
    "top16": 328,
    "graph0": 0,
    "graph41": 41,
    "p41": 41,
    "graph164": 164,
    "p164": 164,
    "p328": 328,
}


def load(key, d):
    if key == "top16":
        return old(key, original / d.name)
    return (ProjectedFlow if key.startswith("p") else AugmentedFlow).load(d / key)


def fit(panel):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    decision = json.loads((cv / "decision.json").read_text())["proposed"]
    orig = load("top16", d)
    b = orig.field.codec.model.codec
    ref = change(profile("comp5158", profiles / panel), b)
    t = dict(np.load(root / panel / "training.npz"))
    f = dict(np.load(profiles / panel / "table_composition.npz"))
    cov = training(panel, orig)[:, 1:]
    test, _, idx, _, genes = partition(panel, "train", False)
    x = test[np.random.default_rng([13700, 3, 1]).integers(len(test), size=128)]
    file = d / "audit.json"
    audit = json.loads(file.read_text()) if file.exists() else {}
    for key, k in configs.items():
        if key in audit:
            continue
        if key == "top16":
            m = orig
            cross = m.chart.cross
            scheme = "graph"
        else:
            scheme = decision[str(k)] if key.startswith("p") else "graph"
            cross = select(cov, b.basis.log_depth, k, scheme)
            cls = ProjectedFlow if key.startswith("p") else AugmentedFlow
            m = cls.fit_from(with_cross(ref, cross), t, f, orig.chart.op.curve)
        info = check(m, d / key, x, genes[idx[0]])
        a = m.encode(x)
        u = m.coordinates(a)
        v = m.path(u, tuple(h[0] for h in m.prepare([genes[idx[0]]])))
        err = abs(m.from_coordinates(u) - a).max()
        repeat = abs(a - m.encode(np.tile(x, (2, 1)))).max()
        assert m.width == orig.width - 328 + k and err < 2e-4 and repeat < 1e-4
        sample = m.from_coordinates(v)
        minimum = np.linalg.eigvalsh(cross.matrix(sample[:, : m.chart.main])).min()
        assert minimum >= -1e-5
        values = []
        for i in range(0, len(cov), 8):
            y = cov[i : i + 8]
            z = cross.approximate(y)
            values.extend(
                np.linalg.norm(y - z, axis=(-2, -1)) / np.linalg.norm(y, axis=(-2, -1))
            )
        info.update(
            scheme=scheme,
            repeat=float(repeat),
            error=float(err),
            minimum=float(minimum),
            train_cov=float(np.mean(values)),
        )
        audit[key] = info
        print(panel, key, info)
        file.write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    for s in sys.argv[1:] or ["H1", *panels]:
        fit(s)
