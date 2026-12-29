"""Paired known-population and unseen-condition tests of augmented transport."""

import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.score_178 import higher, recall, score, seeds
from src.cli.scp_fm.exp_180 import out as old
from src.cli.scp_fm.exp_184 import configs, load, out, panels, root
from src.cli.scp_fm.panel_eval import Experiment, aux, describe, draw_seed, jobs, run
from src.cli.scp_fm.screens import partition

memo = {}


def variants(k, swap=False):
    if k == "base":
        yield "comp5158", dict(curve=False)
    if k == "s512":
        yield "wide5670_locked", dict(curve=False)
    yield k, {}
    if k in ["m2560", "both2560"]:
        yield k + "_off", dict(margins="off")
        yield k + "_no_curve", dict(curve=False)
        yield k + "_shared", dict(margins="shared")
        yield k + "_full", dict(margins="full")
        if swap:
            yield k + "_source", None


def arms(swap, configs=configs, variants=variants):
    return [a for k in configs for a, _ in variants(k, swap)]


class Compare(Experiment):
    config = configs
    origin = out
    load = staticmethod(load)
    variants = staticmethod(variants)

    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.fields = {}
        for k in self.config:
            m = self.load(k, self.origin / path.name)
            self.fields[k] = (m, *m.prepare(self.names))

    def generate(self, i, source, draw):
        for key, (m, c, d) in self.fields.items():
            z = m.coordinates(m.encode(source))
            v = m.transport(z, (c[i], d[i]))
            for name, kwargs in self.variants(key, True):
                if kwargs is None:
                    u = v.copy()
                    j = m.chart.op.nm
                    u[-j:] = z[-j:]
                    yield name, m.decode(u, draw)
                else:
                    yield name, m.decode(v, draw, **kwargs)


def prediction(
    panel,
    workers,
    experiment=Compare,
    reference=old,
    anchors=("comp5158", "wide5670_locked"),
):
    dest = experiment.origin / panel
    run(
        panel,
        root / panel,
        dest,
        "validation",
        workers,
        arms(True, experiment.config, experiment.variants),
        experiment,
    )
    a = np.load(dest / "evaluation.npz")
    b = np.load(reference / panel / "evaluation.npz")
    for k in anchors:
        i, j = list(a["arms"]).index(k), list(b["arms"]).index(k)
        np.testing.assert_array_equal(a["hashes"][..., i], b["hashes"][..., j])
        np.testing.assert_allclose(a["scores"][:, i], b["scores"][:, j], atol=1.0e-7)
        np.testing.assert_allclose(
            a["direct"][:, :, :, i, 0].mean((1, 2)),
            a["means"][np.arange(len(a["idx"])), i, a["idx"]],
            atol=1.0e-6,
        )
    print(panel, "verified anchors")


def errors(w, ref, j):
    return [abs(w[k][j] - ref[k][j]) for k in ["mean", "var", "zero"]]


def test(task):
    i, seed = task
    ids = np.random.default_rng([12601, i, 128, seed, 0]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    x = memo["cells"][memo["edges"][i] + ids]
    j = memo["idx"][i]
    ref = [describe(c, memo["stats"]) for c in x]
    real = list(map(higher, ref))
    draw = draw_seed(i, seed, 0)
    codes = []
    rows = []
    for key, m in memo["models"].items():
        z = np.stack([m.encode(c) for c in x])
        u, v = [m.coordinates(t) for t in z]
        codes.append((z, np.stack([u, v])))

        def decoded():
            if memo.get("read") is not None:
                yield from memo["read"](m, key, u, draw)
                return
            for name, kwargs in memo["variants"](key):
                yield name, m.targets(u, **kwargs)[0], m.decode(u, draw, **kwargs)

        for name, f, y in decoded():
            g = len(m.genes)
            marg = dict(
                mean=f[:g],
                var=(f[2 * g : 3 * g] - f[:g] ** 2) * 128 / 127,
                zero=1 - f[g : 2 * g],
            )
            pred = describe(y, memo["stats"])
            h = higher(pred)
            cycle = np.linalg.norm(m.coordinates(m.encode(y)) - u)
            detail = []
            for w, l in zip(ref, real, strict=True):
                before = [abs(marg[k] - w[k]).mean() for k in ["mean", "var", "zero"]]
                detail.append(
                    np.r_[
                        score(pred, w),
                        aux(pred, w),
                        np.sqrt(((h - l) ** 2).mean(1)),
                        pred["mean"][j] - ref[0]["mean"][j],
                        cycle,
                        errors(pred, w, j),
                        errors(marg, w, j),
                        before,
                    ]
                )
            rows.append(detail)
    return task, (np.asarray(rows), codes)


def readout(
    panel,
    workers,
    experiment=Compare,
    reference=old,
    anchors=(("comp5158", "comp5158"), ("wide5670_locked", "wide5670")),
):
    dest = experiment.origin / panel
    dest.mkdir(exist_ok=True, parents=True)
    cfg = experiment.config
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    valid = np.flatnonzero(sizes >= 256)
    tasks = [(i, s) for s in seeds for i in valid]
    memo.update(
        models={k: experiment.load(k, dest) for k in cfg},
        variants=experiment.variants,
        read=getattr(experiment, "read", None),
        cells=x,
        idx=idx,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        stats=dict(np.load(root / panel / "statistics.npz")),
    )
    with get_context("fork").Pool(workers) as pool:
        data = dict(jobs(pool, test, tasks))
    labels = arms(False, cfg, experiment.variants)
    v = np.stack([data[t][0] for t in tasks]).reshape(
        len(seeds), len(valid), len(labels), 2, -1
    )
    hits = np.stack(
        [
            [recall(np.stack([data[t][1][j][i] for t in tasks])) for i in range(2)]
            for j in range(len(cfg))
        ]
    )
    ref = np.load(reference / panel / "readout.npz")
    np.testing.assert_array_equal(genes[idx[valid]], ref["names"])
    for name, k in anchors:
        i, j = labels.index(name), list(ref["arms"]).index(k)
        expected = ref["values"][:, :, j]
        if expected.shape[-1] not in (20, v.shape[-1]):
            raise ValueError("Unknown reference metrics")
        np.testing.assert_allclose(
            v[:, :, i, :, : expected.shape[-1]], expected, atol=1.0e-7
        )
    assert np.isfinite(v).all()
    np.savez(
        dest / "readout.npz",
        arms=labels,
        keys=list(cfg),
        names=genes[idx[valid]],
        seeds=seeds,
        values=v,
        hits=hits,
    )
    print(panel, "verified", v.mean((0, 1))[:, 0, [1, 2, 3, 4, 21, 22]].round(6))
    memo.clear()


if __name__ == "__main__":
    fn = prediction if "predict" in sys.argv else readout
    for panel in [k for k in sys.argv[1:] if k != "predict"] or ["H1", *panels]:
        fn(panel, int(os.getenv("WORKERS", 8)))
