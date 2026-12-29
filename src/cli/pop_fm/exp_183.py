"""Can a library-aware curve improve extrapolation from the same location code?"""

import json

import numpy as np

from src.cli.pop_fm.exp_181 import load, metrics, panels, parent, root
from src.nn.pop_fm.beta.compact.curve import Curve

out = root.parent / "exp_183"
settings = {
    "base": ("base", None),
    **{
        k + "_" + s: (k, s)
        for k in ["analytic", "shared", "moving"]
        for s in ["all", "relative", "sigma", "both", "large"]
    },
}


def trial(panel):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    m = load("comp5158", parent / panel)
    b = m.field.codec.model.codec
    idx = m.field.codec.model.train["idx"]
    g = len(b.avg)
    low = b.avg <= np.quantile(b.avg, 0.25)
    high = b.avg >= np.quantile(b.avg, 0.75)
    tr = np.load(root / panel / "training.npz")
    a, c = tr["full"][:, 7:9].swapaxes(0, 1).astype(float)
    u = b.lift(b.take(a)).astype(float)
    op = Curve.fit(tr["controls"], g)
    op.save(d / "curve.npz")
    table = []
    prev = None
    v = None
    for k, s in settings.values():
        if k != "base" and k != prev:
            v = op.candidate(u, k)
            prev = k
        y = op.apply(u, k, s, candidate=v)
        np.testing.assert_allclose(op.apply(u[0], k, s), y[0])
        np.testing.assert_array_equal(y[:, :g], u[:, :g])
        table.append(np.stack([metrics(y, t, idx, low, high) for t in [a, c]], axis=1))
    t = np.stack(table, axis=1)
    assert np.isfinite(t).all()
    np.savez(d / "train.npz", values=t, arms=list(settings), names=m.genes[idx])
    print(panel, t.mean(0)[:, 0, :4].round(6))
    return t.mean(0)


def decide(x):
    r = x / x[:, :1].clip(1.0e-10)
    ok = (r[:, :, :, :2] <= 1.02).all((0, 2, 3)) & (
        r[:, :, :, 2:4].mean((0, 2)) <= 1
    ).all(1)
    loss = r[:, :, :, :4].mean((0, 2, 3))
    choice = list(settings)[np.argmin(np.where(ok, loss, np.inf))]
    return dict(
        arms=list(settings),
        allowed=ok.tolist(),
        loss=loss.tolist(),
        chosen=choice,
        config=settings,
    )


if __name__ == "__main__":
    result = decide(np.stack([trial(panel) for panel in ["H1", *panels]]))
    (out / "decision.json").write_text(json.dumps(result, indent=2))
    print(result["chosen"])
