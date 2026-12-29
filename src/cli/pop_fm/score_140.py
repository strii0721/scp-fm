"""Unseen-condition response and within-block collision audit of rate allocation."""

import json
from dataclasses import replace

import numpy as np

from src.cli.pop_fm.exp_140 import out, root
from src.cli.pop_fm.score_138 import check, collect, metrics
from src.nn.pop_fm.beta.allocation import Constrained
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from src.nn.scp_fm.chi import LocalFlow


def collision(b, c):
    # Coverage of the entire panel is reported separately. Choose groups across
    # matched abundance ranges; this stress task depends on the actual grouping.
    rng = np.random.default_rng(14018)
    ids = b.order[: len(b.avg) // 64 * 64].reshape(-1, 64)
    avg = b.avg[ids].mean(1)
    x = c[:96, : len(b.avg)]
    s = []
    for low, high in [(0.025, 0.2), (0.2, 0.6), (0.6, 100.0)]:
        enabled = np.flatnonzero((avg >= low) & (avg < high))
        groups = rng.choice(enabled, len(x))
        j = np.stack([rng.choice(ids[i], 4, replace=False) for i in groups])
        for k in [0, 1, 2, 4]:
            q = x.copy()
            ix = (np.arange(len(x))[:, None], j[:, :k])
            q[ix] *= 0.08
            z = b.combine(q, np.zeros((len(x), b.width - b.depth_index)))
            pred = b.restore_mean(z)
            err = pred - q
            y = np.sqrt(
                np.mean(err[np.arange(len(x))[:, None], j[:, : max(1, k)]] ** 2)
            )
            s.append([low, k, y, np.mean(np.linalg.norm(err, axis=1)), len(enabled)])
    return np.array(s)


def main():
    panel = "H1"
    spec = json.loads((out / "selection.json").read_text())["best"]
    parent = LocalFlow.load(root / panel / "model")
    b = parent.field.codec.model.codec
    c = np.load(root / panel / "training.npz")["controls"]
    prev = json.loads((root.parent / "exp_138/selection.json").read_text())["best"]
    counts, truth = collect(panel)
    results = {}
    for tag, v in spec.items():
        w = Allocated.build(b, v["order"], v["layout"], v["enforce"])
        results[tag] = w
        results[tag + "_toggle"] = replace(w, enforce=not v["enforce"])
    for k in ["chi", "4k", "5k", "6k"]:
        v = prev[k]
        results["prior_" + k] = Constrained.make(
            b, v["layout"], v["order"], v["strategy"], v["enforce"]
        )
    rows = []
    dots = []
    robust = []
    density = []
    for name, w in results.items():
        s, d = check(w, counts, truth)
        u = np.zeros(len(w.order))
        u[w.order[: w.exact]] = 1
        for l, h, m in w.sections:
            u[w.order[l:h]] = len(m) / 64
        density.append(u[: len(b.avg)])
        rows.append(s)
        dots.append(d)
        robust.append(collision(w, c))
        e = np.sqrt(s[..., 2].mean((0, 2)))
        q = s.mean((0, 1, 2))
        q[2] = np.sqrt(q[2])
        print(
            name,
            q[[0, 1, 2, 4, 6, 7, 9]].round(6),
            round(d.mean(), 5),
            np.percentile(e, [50, 90, 100]).round(4),
        )
    np.savez(
        out / "validation.npz",
        metrics=metrics,
        idx=counts,
        arms=list(results),
        values=np.stack(rows),
        dot=np.stack(dots),
        stress=np.stack(robust),
        allocation=np.stack(density),
        base=b.avg,
    )


if __name__ == "__main__":
    main()
