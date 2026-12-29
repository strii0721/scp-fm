"""Condition directions and population spread under fixed positive coordinate changes."""

import json
import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_193 import load, original, out, panels, root
from src.cli.scp_fm.panel_eval import Experiment, env, jobs, run, seeds, source_rows
from src.cli.scp_fm.screens import partition

memo = {}


def arms(keys):
    labels = ["base"]
    for name in keys:
        labels.append(name)
        if not name.endswith("_half"):
            labels.extend([name + "_condition", name + "_noise"])
    return labels


def models(panel, names, keys):
    data = {}
    for k in ["base", *keys]:
        m = load(k, panel)
        data[k] = (m, *m.prepare(names))
    return data


def one(m, c, d, z, i):
    v = m.coordinates(z)
    end = m.transport(v, (c[i], d[i]))
    return v, end


class Compare(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.models = models(path.name, self.names, memo["keys"])

    def generate(self, i, source, draw):
        base, c0, d0 = self.models["base"]
        raw = base.encode(source)
        x0, y0 = one(base, c0, d0, raw, i)
        yield "base", base.decode(y0, draw)
        for name, (m, c, d) in self.models.items():
            if name == "base":
                continue
            r = m.field.scale / base.field.scale
            x, y = one(m, c, d, raw, i)
            yield name, m.decode(y, draw)
            if not name.endswith("_half"):
                # Replace only the fitted off-target direction in the old operator.
                b = base.transport(x0, (c[i] / r, d0[i]))
                yield name + "_condition", base.decode(b, draw)
                # Replace only the noise operator in the same base coordinates.
                u = m.transport(x, (c0[i] * r, d0[i] * r))
                yield name + "_noise", m.decode(u, draw)
                # The common mean and direct shift are invariant in these coordinates.
                np.testing.assert_allclose(
                    m.field.mean / r, base.field.mean, atol=2.0e-10
                )
                np.testing.assert_allclose(d[i] / r, d0[i], atol=2.0e-9)


def score(i):
    data = memo["models"]
    base, c0, d0 = data["base"]
    rows = []
    for seed in seeds:
        for j in range(2):
            ids = source_rows(i, seed, j)
            a = base.encode(env["control"][ids])
            z = base.coordinates(a)
            ref = base.transport(z, (c0[i], d0[i]))
            scores = []
            for name, (m, c, d) in data.items():
                r = m.field.scale / base.field.scale
                x, y = one(m, c, d, a, i)
                ctx = c[i], d[i]
                path = [m.path(x, ctx, steps=n)[-1] / r for n in (16, 32, 64)]
                v = (m.field.mean + c[i] + d[i]) / r
                mean = base.field.mean + c0[i] + d0[i]
                np.testing.assert_allclose(y / r, path[0], atol=1.0e-6)
                # In centered coordinates the conditional velocity at t=0 is drift minus x.
                scores.append(
                    [
                        np.linalg.norm(v - x / r),
                        np.linalg.norm(v - path[2]),
                        np.linalg.norm(path[0] - path[2]),
                        np.linalg.norm(path[1] - path[2]),
                        np.linalg.norm(path[0] - ref),
                        np.linalg.norm(v - mean),
                        np.linalg.norm(path[0] - ref - (v - mean)),
                        np.linalg.norm(x / r - z),
                        np.linalg.norm(m.field.mean / r - base.field.mean),
                        np.linalg.norm(d[i] / r - d0[i]),
                        np.linalg.norm(y / r - path[0]),
                    ]
                )
            rows.append(scores)
    return i, np.array(rows)


def audit(panel, keys, dest, workers):
    control, _, idx, _, genes = partition(panel, "validation", False)
    env["control"] = control
    memo["models"] = models(panel, genes[idx], keys)
    with get_context("fork").Pool(workers) as pool:
        data = dict(jobs(pool, score, list(range(len(idx)))))
    v = np.stack([data[i] for i in range(len(idx))])
    assert np.isfinite(v).all() and np.max(v[..., 7:10]) < 2e-6
    np.savez(
        dest / "convergence.npz", values=v, keys=list(memo["models"]), names=genes[idx]
    )
    print(panel, "convergence", v.mean((0, 1))[:, 1:7])
    env.clear()
    memo.clear()


def predict(panel, keys, dest, workers):
    memo.update(keys=keys)
    run(panel, root / panel, dest, "validation", workers, arms(keys), Compare)
    f = np.load(dest / "evaluation.npz")
    b = np.load(original / panel / "evaluation.npz")
    j = list(b["arms"]).index("base")
    np.testing.assert_array_equal(f["hashes"][..., 0], b["hashes"][..., j])
    np.testing.assert_allclose(f["scores"][:, 0], b["scores"][:, j], atol=1.0e-7)
    print(panel, keys, "verified")
    memo.clear()


if __name__ == "__main__":
    early = "early" in sys.argv
    initial = json.loads((out / "initial.json").read_text())
    if early:
        keys = list(initial)
    else:
        keys = [
            k for k in json.loads((out / "final.json").read_text()) if k not in initial
        ]
    if not keys:
        print("No additional scales")
    else:
        for panel in ["H1", *panels]:
            dest = out / panel if early else out / panel / "additional"
            dest.mkdir(exist_ok=True, parents=True)
            workers = int(os.getenv("WORKERS", 5))
            audit(panel, keys, dest, workers)
            predict(panel, keys, dest, workers)
