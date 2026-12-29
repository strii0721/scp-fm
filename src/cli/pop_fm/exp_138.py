"""Training-only budget screen with a common set of count populations and sparse changes."""

import json
import os
import time
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.allocation import Constrained
from src.nn.scp_fm.chi import LocalFlow

root = Path("../scp-fm/outputs/exp_137")
out = root.parent / "exp_138"
groups = {
    "2k": [
        (0, 4096, 10240, 10, 4),
        (256, 4096, 10240, 8, 3),
        (512, 4608, 8704, 4, 4),
        (768, 2816, 6912, 4, 2),
    ],
    "3k": [
        (0, 4096, 10240, 20, 8),
        (512, 4608, 10752, 12, 8),
        (1024, 5120, 11264, 10, 4),
        (1536, 5632, 9728, 4, 4),
    ],
    "4k": [
        (1024, 4096, 10240, 16, 12),
        (1536, 5632, 11776, 10, 8),
        (2048, 6144, 10240, 8, 6),
        (2560, 4608, 8704, 8, 2),
    ],
    "5k": [
        (1024, 4096, 10240, 28, 16),
        (1536, 5632, 11776, 20, 12),
        (2048, 6144, 10240, 16, 14),
        (3072, 7168, 11264, 8, 6),
    ],
    "6k": [
        (2048, 6144, 12288, 20, 16),
        (3072, 4096, 10240, 16, 16),
        (3584, 7680, 11776, 12, 8),
        (4096, 8192, 12288, 8, 4),
    ],
}
# The two shortest dictionaries in the 2k set may have a slightly different size.
metrics = [
    "source_l2",
    "direct_mae",
    "other_sq",
    "single_mae",
    "triple_mae",
    "null_mae",
    "other_dot",
    "negative_l2",
    "projection_l2",
    "after_clip_l2",
    "constraint_move",
]
memo = {}


def synthetic(c, base):
    rng = np.random.default_rng(13802)
    a = c[:144].astype(float).copy()
    ix = np.argsort(-base)
    bins = np.array_split(ix[base[ix] > 0.012], 4)
    # Fix all synthetic support sets before considering any encoder.
    js = np.stack([rng.choice(bins[i % 4], 3, replace=False) for i in range(len(a))])
    # Three regimes. No shift, a single shift, and three simultaneous shifts.
    mag = np.array([0.0, 0.2, 0.65])[np.arange(144) % 3]
    for i, j in enumerate(js):
        if 48 <= i < 96:
            a[i, j[0]] *= mag[i]
        elif i >= 96:
            a[i, j] *= mag[i]
    return a, js


def setup(panel="H1"):
    m = LocalFlow.load(root / panel / "model")
    s = m.field.codec.model
    b = s.codec
    d = np.load(root / panel / "training.npz")
    g = len(b.avg)
    full = d["full"]
    u = full[:, 1, :g].astype(float)
    v = full[:, 2, :g].astype(float)
    x, js = synthetic(d["controls"][:, :g], b.avg)
    memo.update(
        b=b,
        idx=s.train["idx"],
        x=np.vstack((u, x)),
        second=v,
        support=js,
        tail=m.width - b.n_mean,
    )


def dot_ratio(y, u, v, idx):
    def center(a):
        z = a.astype(float).copy()
        z[np.arange(len(z)), idx] = 0
        return z - z.mean(0)

    a, b, c = map(center, [y, u, v])
    return (a * c).sum() / (b * c).sum().clip(1e-12)


def screen(task):
    group, layout, order = task
    b = Constrained.make(memo["b"], layout, order)
    return losses(b, group, layout, order)


def losses(b, group, layout, order, strategies=("linear", "multi", "posterior")):
    x = memo["x"]
    base = b.avg
    z = b.combine(x, np.zeros((len(x), b.width - b.depth_index), dtype="f"))
    q = b.base_value(z)
    ix = memo["idx"]
    n = len(ix)
    v = memo["second"]
    i = np.arange(n)
    js = memo["support"]
    result = []
    d = b.directions
    for strategy in strategies:
        w = replace(b, strategy=strategy)
        e = w.estimate(z, q)
        proj = e @ d
        change = proj @ b.correction
        for enforce in [False, True]:
            t = q + e
            if enforce:
                t -= change
            y = t.clip(0, 9.211)
            err = y - x
            target = abs(err[i, ix]).mean()
            diff = y[:n] - v
            diff[i, ix] = 0
            se = np.sum(diff * diff, axis=1).mean()
            synth = abs(err[n:][np.arange(len(js))[:, None], js])

            def l2(a):
                return float(np.linalg.norm(a, axis=1).mean())

            vals = [
                l2(err[:n]),
                target,
                se,
                synth[48:96, 0].mean(),
                synth[96:].mean(),
                synth[:48].mean(),
                dot_ratio(y[:n] - base, x[:n] - base, v - base, ix),
                l2(t - y),
                l2((t - q) @ d),
                l2((y - q) @ d),
                l2(change) * enforce,
            ]
            result.append(
                dict(
                    group=group,
                    layout=layout,
                    order=order,
                    strategy=strategy,
                    enforce=enforce,
                    width=b.n_mean + memo["tail"],
                    scores=vals,
                )
            )
    return result


def main():
    tic = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    setup()
    tasks = [
        (g, layout, k)
        for g, ls in groups.items()
        for layout in ls
        for k in ["original", "abundance", "noise", "blend"]
    ]
    with get_context("fork").Pool(int(os.getenv("WORKERS", "6"))) as pool:
        all_rows = []
        for i, rows in enumerate(pool.imap(screen, tasks), 1):
            all_rows.extend(rows)
            if i % 8 == 0:
                print("screen", i, len(tasks), round(time.perf_counter() - tic, 1))
    base = next(
        x
        for x in all_rows
        if x["layout"] == groups["6k"][1]
        and x["order"] == "original"
        and x["strategy"] == "multi"
        and not x["enforce"]
    )
    for a in all_rows:
        ratio = np.array(a["scores"][:6]) / np.array(base["scores"][:6])
        a["objective"] = float(np.exp(np.log(ratio).mean()))
    best = {
        g: min((r for r in all_rows if r["group"] == g), key=lambda a: a["objective"])
        for g in groups
    }
    best["chi"] = base
    for k, v in best.items():
        print(
            k,
            v["width"],
            v["layout"],
            v["order"],
            v["strategy"],
            v["enforce"],
            round(v["objective"], 5),
            np.round(v["scores"], 5),
        )
    (out / "selection.json").write_text(
        json.dumps(dict(metrics=metrics, best=best, rows=all_rows), indent=2)
    )


if __name__ == "__main__":
    main()
