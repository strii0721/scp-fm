"""Re-fit compact population flow matching with 4-64 projected variances."""

import json
import os
import sys

import numpy as np

from src.cli.scp_fm.exp_184 import (
    Curve,
    check,
    curve_root,
    margin_bank,
    panels,
    partition,
    profile,
    profiles,
    root,
)
from src.cli.scp_fm.exp_184 import out as old
from src.nn.scp_fm.augmented import AugmentedFlow
from src.nn.scp_fm.subspace import ProjectionFlow, learn

out = root.parent / "exp_192"
configs = {"base": 0, "r4": 4, "r32": 32, "r64": 64}


def load(name, d):
    if name == "base":
        return AugmentedFlow.load(old / d.name / name)
    return ProjectionFlow.load(d / name)


def fit(panel, workers):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    model = profile("comp5158", profiles / panel)
    t = dict(np.load(root / panel / "training.npz"))
    p = dict(np.load(profiles / panel / "table_composition.npz"))
    curve = Curve.load(curve_root / panel / "curve.npz")
    bg, cells, idx, _, genes = partition(panel, "train", True)
    op = learn(model, t, curve, 64)
    obs = margin_bank(op, bg, cells, t, workers=workers)
    np.savez(d / "measurements.npz", controls=obs[0], full=obs[1])
    print(panel, "pooled", abs(obs[0] - op.take(t["controls"])).max())
    x = bg[np.random.default_rng([13700, 3, 1]).integers(len(bg), size=128)]
    audit = {}
    base = load("base", d)
    basecode = base.encode(x)
    for name, k in configs.items():
        if not k:
            continue
        projection = op.shorten(k)
        m = ProjectionFlow.fit_from(
            model,
            t,
            p,
            curve,
            marginal=(projection, None, "fixed", 1.0),
            measurements=obs,
        )
        a = m.encode(x)
        np.testing.assert_array_equal(a[: base.width], basecode)
        np.testing.assert_allclose(a[-k:], obs[0][1, :k], atol=2e-5)
        y = m.coordinates(a)
        err = float(abs(m.from_coordinates(y) - a).max())
        repeat = float(abs(a - m.encode(np.tile(x, (2, 1)))).max())
        print(panel, k, err, repeat)
        assert err < 5e-4 and repeat < 1e-4
        info = check(m, d / name, x, genes[idx[0]])
        np.testing.assert_array_equal(
            base.decode(base.coordinates(basecode)), m.decode(y, margins="off")
        )
        ref = m.targets(y)[0]
        ctrl = base.targets(base.coordinates(basecode))[0]
        residual = projection.take(t["controls"][1]) - projection.take(ctrl)
        alt = projection.restore(
            ctrl, residual, None, "project", curve.weight(ctrl, "large")
        )
        diff = float(abs(alt - ref).max())
        assert diff < 1e-4 and np.isfinite(ref).all()
        changed = {
            mode: float(np.mean(m.decode(y, margins=mode) != m.decode(y)))
            for mode in ("adapt", "off", "shared")
        }
        info.update(round_trip=err, repeat=repeat, readout=diff, changed=changed)
        print(panel, k, info)
        audit[name] = info
        (d / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    assert (
        json.loads((root.parent / "exp_190" / "decision.json").read_text())["chosen"]
        == "second_project_64"
    )
    for panel in sys.argv[1:] or ["H1", *panels]:
        fit(panel, int(os.getenv("WORKERS", 4)))
