"""Training-only screen of one additive marginal statistic per selected gene."""

import json
import sys
import time

import numpy as np

from src.cli.pop_fm.exp_161 import load, panels, root
from src.cli.pop_fm.exp_161 import out as parent
from src.nn.pop_fm.beta.compact.moments import Margins, marginal_errors, modes

out = root.parent / "exp_181"
widths = (128, 512, 1024, 1536, 2560, 3072, 4096, 5120, 6144, 8192)
names = ["base"] + [f"{k}_{n}" for k in modes for n in widths]


def metrics(y, x, idx, low, high):
    delta = abs(marginal_errors(x, y, len(low)))
    a = (np.arange(len(idx)), idx)
    return np.hstack(
        [
            delta.mean(1),
            delta[a],
            delta[:, low].mean(1),
            delta[:, high].mean(1),
            np.quantile(delta, 0.99, axis=1),
        ]
    )


def trial(panel):
    start = time.perf_counter()
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    m = load("comp5158", parent / panel)
    b = m.field.codec.model.codec
    idx = m.field.codec.model.train["idx"]
    tr = np.load(root / panel / "training.npz")
    g = len(b.avg)
    low = b.avg <= np.quantile(b.avg, 0.25)
    high = b.avg >= np.quantile(b.avg, 0.75)
    ctrl = tr["controls"]
    base = b.lift(b.take(ctrl))
    a, c = tr["full"][:, 1:3].swapaxes(0, 1).astype(float)
    u = b.lift(b.take(a)).astype(float)
    v = m.lift(
        m.coordinates(
            np.r_[
                m.field.codec.model.cross.take(b.take(a[0])),
                m.field.codec.hist.take(tr["high"][0, 1]),
                np.load(parent / panel / "table_composition.npz")["full"][0, 1],
            ]
        )
    )[0]
    np.testing.assert_allclose(v[: 3 * g], u[0, : 3 * g], atol=1.0e-4)
    table = []
    detail = []

    def push(y, changed, n, sel, gap):
        np.testing.assert_array_equal(y[:, :g], u[:, :g])
        table.append(np.stack([metrics(y, t, idx, low, high) for t in [a, c]], axis=1))
        detail.append([n, changed, sel, gap])

    push(u, 0, 0, 0, 0)
    for mode in modes:
        op = Margins.fit(ctrl, base, b.ref.marginal, mode)
        op.save(d / f"{mode}.npz")
        for n in widths:
            k = op.prefix(n)
            code = k.take(a)
            y, changed = k.apply(u, code, report=True)
            push(
                y,
                changed.mean(),
                n,
                np.isin(idx, k.indices).mean(),
                np.mean((k.take(y) - code) ** 2) ** 0.5,
            )
        print(
            panel,
            mode,
            round(time.perf_counter() - start, 2),
            np.stack(table[-len(widths) :]).mean(1)[[0, 4, 7, 9], :, :2],
            flush=True,
        )
    t = np.stack(table, axis=1)
    assert np.isfinite(t).all()
    np.savez(d / "train.npz", values=t, arms=names, names=m.genes[idx], detail=detail)
    return t.mean(0)


def decide(x):
    r = x / x[:, :1].clip(1.0e-10)
    ok = (r[:, :, 1, :2] <= 1.03).all((0, 2)) & (r[:, :, 0, 2:4].mean(0) <= 1.05).all(1)
    loss = r[:, :, 0, :2].mean((0, 2))
    chosen = {}
    for width in (2560, 5120):
        eligible = ok & np.array(
            [k == "base" or k.endswith(f"_{width}") for k in names]
        )
        chosen[str(width)] = names[np.argmin(np.where(eligible, loss, np.inf))]
    return dict(arms=names, allowed=ok.tolist(), loss=loss.tolist(), chosen=chosen)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for panel in sys.argv[1:]:
            trial(panel)
    else:
        result = decide(np.stack([trial(panel) for panel in ["H1", *panels]]))
        (out / "decision.json").write_text(json.dumps(result, indent=2))
        print(result["chosen"])
