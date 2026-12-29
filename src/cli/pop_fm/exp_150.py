"""Validate count readout innovations on known endpoints and actual predictions."""

import json
import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import score, seeds
from src.cli.scp_fm.exp_143 import out as previous
from src.cli.scp_fm.exp_143 import root
from src.cli.scp_fm.panel_eval import Experiment, aux, describe, draw_seed, jobs, run
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.allocation.innovations import Innovations, samples
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_150"
variants = [
    (s + "_" + str(k), amount, k)
    for s, amount in [("fixed", 0.0), ("half", 0.5), ("sample", 1.0)]
    for k in (4, 1, 0)
]
arms = [i[0] for i in variants]
memo = {}


class Sampled(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.psi = AllocatedFlow.load(previous / path.name / "psi")
        self.z = self.psi.prepare(self.names)
        self.prior = Innovations.load(out / path.name / "innovations.npz")

    def generate(self, i, source, draw):
        m = self.psi
        z = m.coordinates(m.encode(source))
        y = m.transport(z, tuple(a[i] for a in self.z))
        yield from samples(m, self.prior, y, draw, variants)


def check(panel):
    model = AllocatedFlow.load(previous / panel / "psi")
    b = model.field.codec.model.codec
    a = np.load(root / panel / "training.npz")
    dest = out / panel
    dest.mkdir(parents=True, exist_ok=True)
    prior = Innovations.fit(model, a)
    prior.save(dest / "innovations.npz")
    x = a["controls"][:128]
    g = len(model.genes)
    z = b.take(x)
    means = b.restore_mean(z)
    delta = np.stack([prior.draw(b, r, j) for j, r in enumerate(means)])
    clipped = (means + delta).clip(0, 9.211) - means

    def measure(u):
        return dict(
            axis=float(abs(u @ b.directions).max()),
            measurement=float(abs(b.project(u)).max()),
            rms=float(np.mean(np.linalg.norm(u, axis=1))),
        )

    report = dict(
        before=measure(delta),
        after=measure(clipped),
        bias=float(np.linalg.norm(clipped.mean(0))),
        lost=float(np.mean(np.var(x[:, :g] - means, axis=0))),
        added=float(np.mean(np.var(clipped, axis=0))),
    )
    assert max(report["before"][v] for v in ["axis", "measurement"]) < 1.0e-6
    (dest / "audit.json").write_text(json.dumps(report, indent=2))
    print("innovation", panel, report)


def job(task):
    i, seed, r = task
    ids = np.random.default_rng([12601, i, 128, seed, r]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    a, b = memo["x"][memo["edges"][i] + ids]
    exp = memo["exp"]
    m = exp.psi
    truth = [describe(v, exp.stats) for v in (a, b)]
    v = m.coordinates(m.encode(a))
    result = []
    for k, y in samples(m, exp.prior, v, draw_seed(i, seed, r), variants):
        u = describe(y, exp.stats)
        result.append([np.r_[score(u, w), aux(u, w)] for w in truth])
    return task, np.stack(result)


def observed(panel, workers):
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    valid = np.flatnonzero(sizes >= 256)
    exp = Sampled(root / panel, idx, genes, arms)
    memo.update(x=x, sizes=sizes, edges=np.r_[0, np.cumsum(sizes)], exp=exp)
    tasks = [(i, seed, r) for seed in seeds for r in range(2) for i in valid]
    with get_context("fork").Pool(workers) as pool:
        results = dict(jobs(pool, job, tasks))
    values = np.stack([results[t] for t in tasks]).reshape(
        6, len(valid), len(arms), 2, -1
    )
    ref = np.load(previous / panel / "readout.npz")
    np.testing.assert_array_equal(genes[idx[valid]], ref["names"])
    np.testing.assert_allclose(
        values[:, :, 0],
        ref["values"][:, :, list(ref["arms"]).index("psi")],
        atol=1.0e-7,
    )
    np.savez(
        out / panel / "readout.npz",
        arms=arms,
        values=values,
        names=ref["names"],
        metrics=ref["metrics"],
    )
    memo.clear()
    print("known", panel, values.mean((0, 1))[:, :, [0, 1, 2]].round(5))


def prediction(panel, workers):
    run(panel, root / panel, out / panel, "validation", workers, arms, Sampled)
    a = np.load(out / panel / "evaluation.npz")
    u = np.load(previous / panel / "evaluation.npz")
    for j, k in [(0, "psi"), (2, "marginal")]:
        np.testing.assert_array_equal(
            a["hashes"][..., j], u["hashes"][..., list(u["arms"]).index(k)]
        )
    d = a["dispersion"].mean((0, 1))
    print("scatter", panel, (d[:-1] / d[-1]).round(4))


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", "6"))
    for panel in sys.argv[1:] or ["H1", *panels]:
        check(panel)
        prediction(panel, workers)
        observed(panel, workers)
