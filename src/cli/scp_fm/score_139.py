"""Identical held-out inputs and independent readout noise for every budget."""

import os
import sys
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import metrics, score, seeds
from src.cli.scp_fm.exp_139 import keys, out, root
from src.cli.scp_fm.panel_eval import Experiment, aux, describe, draw_seed, jobs, run
from src.cli.scp_fm.screens import partition
from src.nn.scp_fm.psi import CompactFlow

memo = {}


class Five(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.models = {k: CompactFlow.load(out / path.name / k) for k in keys}
        self.c = {k: m.prepare(self.names) for k, m in self.models.items()}

    def generate(self, i, source, draw):
        for key, m in self.models.items():
            c, d = self.c[key]
            z = m.coordinates(m.encode(source))
            yield key, m.decode(m.transport(z, (c[i], d[i])), draw)


def oracle(task):
    i, seed, r = task
    ids = np.random.default_rng([12601, i, 128, seed, r]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    assert len(np.unique(ids)) == 256
    a, b = memo["cells"][memo["edges"][i] + ids]
    exp = memo["exp"]
    left, right = [describe(x, exp.stats) for x in [a, b]]
    results = []
    feats = []
    for m in exp.models.values():
        codes = np.stack([m.encode(x) for x in [a, b]])
        u, v = [m.coordinates(x) for x in codes]
        feats.append((codes, np.stack([u, v])))
        pred = describe(m.decode(u, draw_seed(i, seed, r)), exp.stats)
        results.append([np.r_[score(pred, t), aux(pred, t)] for t in [left, right]])
    return task, np.stack(results), feats


def recall(x):
    result = []
    for v in x.reshape(6, -1, 2, x.shape[-1]):
        d = cdist(v[:, 0], v[:, 1])
        result.append([u.argmin(1) == np.arange(len(u)) for u in [d, d.T]])
    return np.array(result)


def observed(panel, workers, keys=keys, out=out, factory=Five):
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    valid = np.flatnonzero(sizes >= 256)
    exp = factory(root / panel, idx, genes, keys)
    memo.update(exp=exp, cells=x, edges=np.r_[0, np.cumsum(sizes)], sizes=sizes)
    tasks = [(i, seed, r) for seed in seeds for r in range(2) for i in valid]
    result = {}
    with get_context("fork").Pool(workers) as pool:
        for task, s, v in jobs(pool, oracle, tasks):
            result[task] = s, v
    values = np.stack([result[t][0] for t in tasks]).reshape(
        6, len(valid), len(keys), 2, -1
    )
    hits = np.stack(
        [
            [recall(np.stack([result[t][1][j][i] for t in tasks])) for i in range(2)]
            for j in range(len(keys))
        ]
    )
    ref = np.load(root / panel / "readout.npz")
    np.testing.assert_array_equal(genes[idx[valid]], ref["names"])
    np.testing.assert_allclose(
        values[:, :, 0],
        ref["values"][:, :, list(ref["arms"]).index("chi")],
        atol=1.0e-7,
    )
    np.savez(
        out / panel / "readout.npz",
        arms=keys,
        names=genes[idx[valid]],
        values=values,
        hits=hits,
        metrics=metrics
        + ["local_gram", "complexity_w2", "norm_sw2", "normalized_tail"],
    )
    for k, v, h in zip(keys, values.mean((0, 1)), hits.mean((2, 3, 4)), strict=True):
        print(panel, k, h.round(4), v[:, [0, 1, 2, 4, 5, 8, 12]].round(5))
    memo.clear()


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", "10"))
    for panel in sys.argv[2:] or [*panels, "H1"]:
        if sys.argv[1:2] == ["known"]:
            observed(panel, workers)
        else:
            scores = run(
                panel, root / panel, out / panel, "validation", workers, keys, Five
            )
            a = np.load(out / panel / "evaluation.npz")
            b = np.load(root / panel / "evaluation.npz")
            j = list(b["arms"]).index("chi")
            np.testing.assert_array_equal(a["hashes"][..., 0], b["hashes"][..., j])
            np.testing.assert_allclose(scores[:, 0], b["scores"][:, j], atol=1e-7)
            print(panel, "all baseline hashes match")
