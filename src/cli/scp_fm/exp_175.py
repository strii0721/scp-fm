"""Matched assessment of integer readout with and without location control."""

import json
import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_161 import load, root
from src.cli.pop_fm.exp_161 import out as pretrained
from src.cli.pop_fm.exp_174 import out as locked
from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import score, seeds
from src.cli.scp_fm.exp_168 import out as previous
from src.cli.scp_fm.panel_eval import Experiment, aux, describe, draw_seed, jobs, run
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.compact.marginal import refine

out = root.parent / "exp_175"
arms = ["initial", "old", "initial_8"]
memo = {}


def versions(m, z, draw, config):
    a = m.decode(z, draw, strength=0.1)
    yield "initial", a
    w = m.field.codec.model.codec.basis.axes
    goal = m.lift(z)[0]
    for name in arms[1:]:
        b, t, k = refine(a, w, goal, draw, **config[name])
        assert b.min() >= 0 and np.all(np.diff(t) <= 0)
        np.testing.assert_array_equal(a.sum(1), b.sum(1))
        yield name, b


class Compare(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.m = load("comp5158", pretrained / path.name)
        self.ctx = self.m.prepare(self.names)
        self.config = json.loads((locked / "decision.json").read_text())["config"]

    def generate(self, i, source, draw):
        z = self.m.coordinates(self.m.encode(source))
        c, d = self.ctx
        yield from versions(
            self.m, self.m.transport(z, (c[i], d[i])), draw, self.config
        )


def job(task):
    i, s = task
    r = np.random.default_rng([12601, i, 128, s, 0]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    a, b = memo["x"][memo["edges"][i] + r]
    m = memo["m"]
    stats = memo["stats"]
    real = [describe(v, stats) for v in [a, b]]
    z = m.coordinates(m.encode(a))
    values = []
    for name, u in versions(m, z, draw_seed(i, s, 0), memo["config"]):
        pred = describe(u, stats)
        e = z - m.coordinates(m.encode(u))
        d = np.r_[[np.linalg.norm(e[j]) for j in m.chart.sections], np.linalg.norm(e)]
        values.append([np.r_[score(pred, t), aux(pred, t), d] for t in real])
    return task, np.stack(values)


def trial(panel, workers, config):
    path = out / panel
    path.mkdir(exist_ok=True, parents=True)
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    memo.update(
        x=x,
        m=load("comp5158", pretrained / panel),
        config=config,
        stats=dict(np.load(root / panel / "statistics.npz")),
        edges=np.r_[0, np.cumsum(sizes)],
        sizes=sizes,
    )
    valid = np.flatnonzero(sizes >= 256)
    tasks = [(i, s) for s in seeds for i in valid]
    with get_context("fork").Pool(workers) as pool:
        rows = dict(jobs(pool, job, tasks))
    v = np.stack([rows[t] for t in tasks]).reshape(
        len(seeds), len(valid), len(arms), 2, -1
    )
    ref = np.load(previous / panel / "readout.npz")
    np.testing.assert_array_equal(ref["names"], genes[idx[valid]])
    np.testing.assert_allclose(v[:, :, :2], ref["values"], atol=1e-7)
    assert np.isfinite(v).all()
    np.savez(path / "readout.npz", values=v, names=ref["names"], seeds=seeds, arms=arms)
    memo.clear()
    run(panel, root / panel, path, "validation", workers, arms, Compare)
    a, b = [np.load(q / "evaluation.npz") for q in [path, previous / panel]]
    np.testing.assert_array_equal(a["hashes"][..., :2], b["hashes"][..., :2])
    np.testing.assert_allclose(a["scores"][:, :2], b["scores"][:, :2], atol=1e-7)
    print("verified", panel)


if __name__ == "__main__":
    choice = json.loads((locked / "decision.json").read_text())
    assert choice["chosen"] == arms[-1]
    for panel in sys.argv[1:] or ["H1", *panels]:
        trial(panel, int(os.getenv("WORKERS", 6)), choice["config"])
