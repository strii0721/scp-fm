"""Equivalent count features can disagree on continuous group simulations."""

import numpy as np
import torch
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_157 import (
    cfg,
    coefs,
    continuous,
    jobs,
    main,
    measured,
    simulate,
)
from src.cli.pop_fm.exp_235 import arms as old
from src.cli.pop_fm.exp_235 import assets as models
from src.cli.pop_fm.exp_235 import out as previous
from src.nn.pop_fm.beta.compact.composition import grid
from src.nn.pop_fm.beta.histograms import histogram

out = previous.parent / "exp_241"
names = [
    "original",
    "linear",
    "squared",
    "root",
    "no_detect",
    "no_profile",
    "profile",
    "detect",
    "log",
    "energy",
    "soft",
]
arms = [k + s for k in names for s in ["_raw", "_fm"]] + ["mean"]
sl = slice(-128, -96)


def assets(line):
    bank, c = models(line)
    return {"m2816": bank["m2816"]}, c


def level(x, depth):
    return (np.expm1(x) * (depth / 10000) / (1 - 1e-5)).clip(0, 1)


def extend(m, x, t, f):
    u = m.chart.profile
    assert tuple(u.indices) == (0, 1, 2, 3)
    if x is None:
        alt = [t, f] * 3
    else:
        v = level(x, np.exp(m.codec.basis.log_depth))
        points = [v.mean(-1), np.square(v).mean(-1), np.sqrt(v, out=v).mean(-1)]
        alt = []
        for h in points:
            z = t.copy()
            y = np.arcsinh((h - u.offset[0]) / u.scale[0])
            z[:, sl] = np.stack([histogram(row[:, None], grid) for row in y])
            alt.extend([z, m.coordinates(z)])

    def parts(a):
        return [
            np.column_stack((a[:, :-128], a[:, -96:])),
            a[:, :-128],
            a[:, -128:],
            *np.split(a[:, -128:], 4, axis=-1),
        ]

    return [
        t,
        f,
        *alt,
        *(a for pair in zip(parts(t), parts(f), strict=True) for a in pair),
    ]


def score(pair, out):
    li, r = pair
    line, sim, masks, ref, bank, c = jobs[li]
    ids = line.real("test", cfg)[1][r].transpose(1, 0, 2)
    n = ids.shape[1]
    m = bank["m2816"]
    for idx in ids.reshape(-1, ids.shape[-1]):
        a = c[idx]
        depth = a.sum(1, dtype=float)[:, None]
        x = np.log1p(a[:, :-1] * (10000 / depth)).astype("f")
        np.testing.assert_array_equal(level(x, depth), x != 0)
    t, f, g = measured(bank, c, ids)
    d = {"real": np.stack([cdist(a[:n], a[n:]) for a in [*extend(m, None, t, f), g]])}
    for k, coeff in coefs.items():
        values = []
        for j in range(r * n, (r + 1) * n):
            inp = torch.from_numpy(line.x[sim[j]]).double()[None]
            h = simulate(inp, torch.from_numpy(masks[j : j + 1]), coeff)[0].numpy()
            l = h.shape[2]
            x = h.reshape(-1, *h.shape[-2:])
            t, f, g = continuous(bank, x)
            fields = [*extend(m, x, t, f), g]
            values.append(
                [[cdist(a, b) for a, b in v.reshape(3, 2, l, -1)] for v in fields]
            )
        d[k] = np.stack(values, axis=1)
    path = f"geo_{li}_{r}.npz"
    ref = np.load(previous / path)
    for k in d:
        for i, j in enumerate(["m2816_raw", "m2816_fm", "mean"]):
            np.testing.assert_allclose(
                d[k][i if i < 2 else -1], ref[k][old.index(j)], rtol=1e-6, atol=1e-7
            )
    np.savez(out / path, **d)
    return pair


if __name__ == "__main__":
    main(out, arms, assets, worker=score)
    d = np.load(out / "results.npz")
    for i in range(2, 8):
        np.testing.assert_array_equal(
            d["scores"][:, i, [3, 7]], d["scores"][:, i % 2, [3, 7]]
        )
    print("verified equivalent count encoders")
