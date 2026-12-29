"""Refit and evaluate shorter flows without sacrificing the shape coordinates."""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_172 import build
from src.cli.pop_fm.exp_172 import out as decision
from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import score, seeds
from src.cli.scp_fm.exp_168 import out as reference
from src.cli.scp_fm.exp_170 import check, locations, root
from src.cli.scp_fm.panel_eval import Experiment, aux, describe, draw_seed, jobs, run
from src.cli.scp_fm.score_139 import recall
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.compact.risk import risk_table
from src.nn.scp_fm.composition import ProfileFlow
from src.nn.scp_fm.omega import OmegaFlow, training_moments
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_173"
configs = {
    "w3398": (2560, "walsh"),
    "r3398": (2560, "blend_2"),
    "w4102": (3264, "walsh"),
    "w4550": (3712, "walsh"),
    "w4934": (4096, "walsh"),
    "r4934": (4096, "blend_0"),
}
arms = ["comp5158", *configs]
memo = {}


def fit(seed, panel, d, keys):
    src = locations(seed, panel)
    d.mkdir(exist_ok=True, parents=True)
    bg, _, idx, sizes, genes = partition(panel, "train")
    train = dict(np.load(src["fit"] / "training.npz"))
    psi = AllocatedFlow.load(src["comparisons"] / "psi")
    cache = training_moments(psi, train)
    b = psi.field.codec.model.codec
    costs = dict(
        walsh=np.load(src["allocation"] / "table.npy"), blend=risk_table(b, "blend")
    )
    source = ProfileFlow.load(src["profiles"] / "comp5158")
    profiles = np.load(src["profiles"] / "table_composition.npz")
    bank = source.chart.profile, profiles["controls"], profiles["full"]
    if seed == 13700:
        x = np.load(decision / panel / "cost.npz")
        np.testing.assert_allclose(x["blend"], costs["blend"], rtol=1e-6, atol=1e-7)
    audit = {"comp5158": dict(width=source.width)}
    for key in keys:
        w, name = configs[key]
        tic = time.perf_counter()
        c = build(b, costs, w, name)
        m = OmegaFlow.fit_from(psi, train, 8, 128, c, cache)
        model = ProfileFlow.fit_from(m, train, bank)
        elapsed = time.perf_counter() - tic
        row = check(model, d / key, bg[:128], genes[idx[0]])
        row.update(seconds=elapsed, observed=c.limit, exact=c.exact)
        assert model.width == source.width + w - 4320
        audit[key] = row
        print(seed, panel, key, row)
    (d / "audit.json").write_text(json.dumps(audit, indent=2))


def models(panel):
    path = locations(13700, panel)["profiles"]
    return {
        k: ProfileFlow.load((path if k == "comp5158" else out / panel) / k)
        for k in arms
    }


class Compare(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.models = models(path.name)
        self.ctx = {k: m.prepare(self.names) for k, m in self.models.items()}

    def generate(self, i, source, draw):
        for key, m in self.models.items():
            c, d = self.ctx[key]
            z = m.coordinates(m.encode(source))
            yield key, m.decode(m.transport(z, (c[i], d[i])), draw, strength=0.1)


def job(task):
    i, seed, r = task
    ids = np.random.default_rng([12601, i, 128, seed, r]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    x = memo["cells"][memo["edges"][i] + ids]
    j = memo["idx"][i]
    ref = [describe(a, memo["stats"]) for a in x]
    scores = []
    extra = []
    codes = []
    for m in memo["models"].values():
        tic = time.perf_counter()
        z = np.stack([m.encode(u) for u in x])
        u, v = [m.coordinates(a) for a in z]
        duration = (time.perf_counter() - tic) / 2.0
        draw = draw_seed(i, seed, r)
        tic = time.perf_counter()
        y = m.decode(u, draw, strength=0.1)
        elapsed = time.perf_counter() - tic
        g = len(m.genes)
        goal = m.lift(u)[0][:g].astype(float)
        pred = describe(y, memo["stats"])
        difference = pred["mean"] - ref[0]["mean"]
        off = difference.copy()
        off[j] = 0
        rec = m.coordinates(m.encode(y))
        codes.append((z, np.stack([u, v])))
        scores.append([np.r_[score(pred, a), aux(pred, a)] for a in ref])
        extra.append(
            [
                np.linalg.norm(goal - ref[0]["mean"]),
                goal[j] - ref[0]["mean"][j],
                difference[j],
                np.linalg.norm(off),
                np.linalg.norm(rec - u),
                duration,
                elapsed,
            ]
        )
    return task, (np.stack(scores), np.stack(extra), codes)


def readout(panel, d, workers):
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    valid = np.flatnonzero(sizes >= 256)
    memo.update(
        cells=x,
        sizes=sizes,
        idx=idx,
        models=models(panel),
        edges=np.r_[0, np.cumsum(sizes)],
        stats=dict(np.load(root / panel / "statistics.npz")),
    )
    tasks = [(i, s, r) for s in seeds for r in range(2) for i in valid]
    with get_context("fork").Pool(workers) as pool:
        table = dict(jobs(pool, job, tasks))
    a, b = [
        np.stack([table[k][q] for k in tasks]).reshape(
            6, len(valid), *table[tasks[0]][q].shape
        )
        for q in (0, 1)
    ]
    hits = np.stack(
        [
            [recall(np.stack([table[k][2][j][i] for k in tasks])) for i in range(2)]
            for j in range(len(arms))
        ]
    )
    rep = np.load(reference / panel / "readout.npz")
    np.testing.assert_array_equal(genes[idx[valid]], rep["names"])
    np.testing.assert_allclose(a[::2, :, 0], rep["values"][:, :, 0, :, :16], atol=1e-7)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.savez(
        d / "readout.npz", arms=arms, names=rep["names"], values=a, extra=b, hits=hits
    )
    print(panel, "reconstruction", a.mean((0, 1))[:, :, [0, 1, 2]].round(5))
    memo.clear()


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", 8))
    data = json.loads((decision / "decision.json").read_text())
    assert data["chosen"] == ["blend_2", "walsh", "walsh", "blend_0"]
    selected = [x for x in sys.argv[1:] if x not in ("resume", "train")] or [
        "H1",
        *panels,
    ]
    for panel in selected:
        d = out / panel
        if "resume" not in sys.argv or not (d / "audit.json").exists():
            fit(13700, panel, d, configs)
    if "train" not in sys.argv:
        for panel in selected:
            d = out / panel
            if "resume" not in sys.argv or not (d / "readout.npz").exists():
                readout(panel, d, workers)
            run(panel, root / panel, d, "validation", workers, arms, Compare)
            old = np.load(reference / panel / "evaluation.npz")
            a = np.load(d / "evaluation.npz")
            np.testing.assert_array_equal(a["hashes"][..., 0], old["hashes"][..., 0])
            np.testing.assert_allclose(
                a["scores"][:, 0], old["scores"][:, 0], atol=1e-7
            )
            print("verified", panel)
