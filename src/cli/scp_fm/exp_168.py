"""Paired marginal refinement at fixed reconstruction and transport endpoints."""

import json
import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_161 import load, root
from src.cli.pop_fm.exp_161 import out as pretrained
from src.cli.pop_fm.exp_164 import out as affine
from src.cli.pop_fm.exp_166 import out as known
from src.cli.pop_fm.exp_167 import out as train
from src.cli.pop_fm.exp_167 import settings
from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import score, seeds
from src.cli.scp_fm.exp_165 import out as predicted
from src.cli.scp_fm.panel_eval import Experiment, aux, describe, draw_seed, jobs, run
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.compact.marginal import refine
from src.nn.scp_fm.additive import AdditiveFlow

out = root.parent / "exp_168"
memo = {}
arms = ["root", "root_refined", "affine", "affine_refined"]


def selection():
    record = json.loads((train / "choice.json").read_text())
    if not record["configuration"]:
        return record["arms"][1 + np.argmin(record["values"][1:])]
    return record["choice"]


def pair(m, z, draw, config):
    y = m.decode(z, draw, strength=0.1)
    yield y
    u, trace, moves = refine(
        y, m.field.codec.model.codec.basis.axes, m.lift(z)[0], draw, **config
    )
    np.testing.assert_array_equal(u.sum(1), y.sum(1))
    assert u.min() >= 0 and np.all(np.diff(trace) <= 0)
    yield u


class Compare(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.models = {
            "root": load("comp5158", pretrained / path.name),
            "affine": AdditiveFlow.load(affine / path.name / "comp5158_affine"),
        }
        self.ctx = {k: v.prepare(self.names) for k, v in self.models.items()}
        self.config = settings[selection()]

    def generate(self, i, source, draw):
        for name, m in self.models.items():
            a, b = self.ctx[name]
            z = m.transport(m.coordinates(m.encode(source)), (a[i], b[i]))
            for suffix, y in zip(
                ["", "_refined"], pair(m, z, draw, self.config), strict=True
            ):
                yield name + suffix, y


def job(task):
    i, seed = task
    ids = np.random.default_rng([12601, i, 128, seed, 0]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    a, b = memo["cells"][memo["edges"][i] + ids]
    m = memo["m"]
    stats = memo["stats"]
    ref = [describe(v, stats) for v in [a, b]]
    z = m.coordinates(m.encode(a))
    values = []
    for u in pair(m, z, draw_seed(i, seed, 0), memo["config"]):
        pred = describe(u, stats)
        h = m.coordinates(m.encode(u))
        d = np.r_[
            [np.linalg.norm((z - h)[s]) for s in m.chart.sections],
            np.linalg.norm(z - h),
        ]
        values.append([np.r_[score(pred, t), aux(pred, t), d] for t in ref])
    return task, np.stack(values)


def readout(panel, d, workers):
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    memo.update(
        cells=x,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        config=settings[selection()],
        m=load("comp5158", pretrained / panel),
        stats=dict(np.load(root / panel / "statistics.npz")),
    )
    valid = np.flatnonzero(sizes >= 256)
    tasks = [(i, seed) for seed in seeds for i in valid]
    with get_context("fork").Pool(workers) as pool:
        data = dict(jobs(pool, job, tasks))
    v = np.stack([data[k] for k in tasks]).reshape(len(seeds), len(valid), 2, 2, -1)
    old = np.load(known / panel / "readout.npz")
    k = list(old["arms"]).index("light")
    np.testing.assert_array_equal(genes[idx[valid]], old["names"])
    np.testing.assert_allclose(v[:, :, 0, :, :16], old["values"][:, :, k], atol=1e-7)
    np.testing.assert_allclose(v[:, :, 0, 0, -1], old["errors"][:, :, k, -1], atol=1e-5)
    assert np.isfinite(v).all()
    np.savez(
        d / "readout.npz",
        values=v,
        arms=["root", "root_refined"],
        names=old["names"],
        seeds=seeds,
    )
    print("readout", panel, v.mean((0, 1))[:, :, [1, 2, 3, 4, 5, 12, 13, -1]].round(6))
    memo.clear()


def verify(panel, d):
    a = np.load(d / "evaluation.npz")
    b = np.load(predicted / panel / "evaluation.npz")
    np.testing.assert_array_equal(a["names"], b["names"])
    for i, key in [(0, "root"), (2, "affine")]:
        j = list(b["arms"]).index("comp5158_" + key + "_light")
        np.testing.assert_array_equal(a["hashes"][..., i], b["hashes"][..., j])
        np.testing.assert_allclose(a["scores"][:, i], b["scores"][:, j], atol=1e-7)
    print("verified", panel)


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", 6))
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(
        json.dumps(dict(name=selection(), config=settings[selection()]), indent=2)
    )
    for panel in sys.argv[1:] or ["H1", *panels]:
        if panel == "verify":
            continue
        d = out / panel
        d.mkdir(exist_ok=True)
        if "verify" not in sys.argv:
            readout(panel, d, workers)
            run(panel, root / panel, d, "validation", workers, arms, Compare)
        if (predicted / panel / "evaluation.npz").exists():
            verify(panel, d)
        else:
            print("verification pending", panel)
