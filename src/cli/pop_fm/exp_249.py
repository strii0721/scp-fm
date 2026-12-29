"""Evaluate equal-energy ordered profiles in the historical geometry benchmark."""

import json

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
from src.cli.pop_fm.exp_234 import old
from src.cli.pop_fm.exp_234 import out as train
from src.cli.pop_fm.exp_235 import arms as prior
from src.cli.pop_fm.exp_235 import out as prev
from src.cli.pop_fm.exp_241 import assets as source
from src.cli.scp_fm.paired import Paired
from src.nn.pop_fm.beta.compact.ordered import coordinates
from src.nn.scp_fm.composition import expressions

out = prev.parent / "exp_249"
arms = ["sphere", "arcsine", "cdf", "weighted", "tangent", "mean"]
profiles = {}


def assets(line):
    bank, c = source(line)
    m = bank["m2816"]
    seed = json.loads((train / line.name / "fit.json").read_text())["seed"]
    rows = np.load(old / line.name / "rows.npz")["control"]
    p = m.chart.profile
    v = np.concatenate(
        [
            p.values(expressions(c[rows[i : i + 256]], len(p.center)))
            for i in range(0, len(rows), 256)
        ]
    )
    x = []
    for i in range(384):
        rng = np.random.default_rng([seed, 3, i])
        x.append(p.profile(v[rng.integers(len(v), size=128)]))
    data = {}
    for style in arms[:-1]:
        h = coordinates(np.stack(x), style)
        w = 0.4 * np.sqrt(0.04 / h.var(0).sum())
        if style == "sphere":
            np.testing.assert_allclose(w, m.field.scale[-128:], rtol=1e-5)
            np.testing.assert_allclose(h.mean(0), m.field.center[-128:], atol=1e-6)
        data[style] = (h.mean(0), w)
    profiles[line.name] = data
    return bank, c


def expand(line, raw, f, g):
    result = [f]
    for style in arms[1:-1]:
        center, w = profiles[line.name][style]
        z = f.copy()
        z[:, -128:] = (coordinates(raw[:, -128:], style) - center) * w
        result.append(z)
    return [*result, g]


def score(pair, out):
    li, r = pair
    line, sim, masks, ref, bank, c = jobs[li]
    ids = line.real("test", cfg)[1][r].transpose(1, 0, 2)
    n = ids.shape[1]
    d = {
        "real": np.stack(
            [cdist(a[:n], a[n:]) for a in expand(line, *measured(bank, c, ids))]
        )
    }
    for k, coeff in coefs.items():
        values = []
        for j in range(r * n, (r + 1) * n):
            x = torch.from_numpy(line.x[sim[j]]).double()[None]
            h = simulate(x, torch.from_numpy(masks[j : j + 1]), coeff)[0].numpy()
            l = h.shape[2]
            z = expand(line, *continuous(bank, h.reshape(-1, *h.shape[-2:])))
            values.append([[cdist(a, b) for a, b in v.reshape(3, 2, l, -1)] for v in z])
        d[k] = np.stack(values, axis=1)
    path = f"geo_{li}_{r}.npz"
    anchor = np.load(prev / path)
    for k in d:
        np.testing.assert_allclose(
            d[k][0], anchor[k][prior.index("m2816_fm")], atol=1e-7
        )
        np.testing.assert_allclose(d[k][-1], anchor[k][-1], atol=1e-7)
    np.savez(out / path, **d)
    return pair


def summarize(file, label):
    f = np.load(file)
    p = Paired(f["lines"], f["names"], seed=23501)
    x = f["scores"]
    methods = f["arms"]
    diff = p.compare(x, methods, [(k, "mean") for k in methods[:-1]])
    np.savez(
        out / ("paired_" + label + ".npz"),
        arms=methods[:-1],
        targets=p.groups,
        diff=diff,
        summary=p.summarize(x),
        keys=f["keys"],
    )


if __name__ == "__main__":
    main(out, arms, assets, worker=score)
    summarize(prev / "results.npz", "235")
    summarize(out / "results.npz", "249")
    print("checked geometry and matched comparisons")
