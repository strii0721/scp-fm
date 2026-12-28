"""Test full count recovery and the channel tied to gene-wise centers."""

import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_178 import load, panels, root
from src.cli.pop_fm.exp_178 import out as trained
from src.cli.pop_fm.score_178 import bands, contrast, example, features, jobs, partition
from src.cli.scp_fm.exp_180 import out as prev

out = root.parent / "exp_185"
keys = ["comp5158", "wide5670"]
modes = ["native", "common_lower", "common_profile", "only_profile"]
memo = {}


def test(task):
    parent = memo["models"]["comp5158"].field.codec.model.codec
    cells, w = example(parent, memo["bg"], task)
    t = np.stack([features(h) @ w for h in cells])
    center = t[0].mean(0)
    sd = t[0].std(0)
    r = contrast(t, center, sd)
    draw = 17609 + task[0]
    v = []
    for key, m in memo["models"].items():
        a, b = [m.encode(c) for c in cells]
        cut = m.chart.main + 32
        j = m.chart.core.width
        sl = slice(j, j + 128)
        diff = np.linalg.norm((a[sl] - b[sl]).reshape(4, 32), axis=1)
        assert max(diff[[0, 1, 3]]) < 1.0e-4
        tied = b.copy()
        tied[:cut] = a[:cut]
        fixed = tied.copy()
        fixed[sl] = a[sl]
        isolated = a.copy()
        isolated[sl] = b[sl]
        args = dict(strength=0.1)
        if key == "wide5670":
            args.update(preserve=7)
        u = m.coordinates(a)
        x = m.decode(u, draw, **args)
        h = features(x) @ w
        record = []
        for i in [b, tied, fixed, isolated]:
            z = m.coordinates(i)
            y = m.decode(z, draw, **args)
            d = contrast(np.stack([h, features(y) @ w]), center, sd)
            record.append(
                np.r_[
                    r[0] - r[1],
                    d[0] - d[1],
                    np.linalg.norm(u - z),
                    np.mean(x != y),
                    diff,
                ]
            )
        v.append(record)
    return task, np.asarray(v)


def run(panel, workers):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    memo.update(
        models={k: load(k, trained / panel) for k in keys},
        bg=partition(panel, "train")[0],
    )
    tasks = [(i, k) for i in range(8) for k in bands]
    with get_context("fork").Pool(workers) as pool:
        data = dict(jobs(pool, test, tasks))
    values = np.stack([data[t] for t in tasks]).reshape(
        8, len(bands), len(keys), len(modes), -1
    )
    ref = np.load(prev / panel / "contrast.npz")
    for i, k in enumerate(keys):
        j = list(ref["arms"]).index(k)
        np.testing.assert_allclose(
            values[:, :, i, 2, :6], ref["values"][:, :, j], atol=1.0e-8
        )
    np.testing.assert_array_equal(values[:, :, 0, 0, 6:], values[:, :, 1, 0, 6:])
    assert np.isfinite(values).all()
    np.savez(d / "audit.npz", values=values, bands=bands, keys=keys, modes=modes)
    memo.clear()
    print(panel, "checked", values.mean(0)[:, :, :, 3].round(6))


if __name__ == "__main__":
    for panel in ["H1", *panels]:
        run(panel, int(os.getenv("WORKERS", 6)))
