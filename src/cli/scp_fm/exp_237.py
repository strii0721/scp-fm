"""Matched training replicates, true readout and interventions on conditional drift."""

import os
import sys

import numpy as np

from src.cli.scp_fm.exp_202 import out as reference
from src.cli.scp_fm.exp_202 import root
from src.cli.scp_fm.exp_233 import keys, load, screens, train_seeds
from src.cli.scp_fm.exp_233 import out as trained
from src.cli.scp_fm.paired import Paired, identify
from src.cli.scp_fm.panel_eval import Experiment, run
from src.cli.scp_fm.score_184 import Compare, readout

out = trained.parent / "exp_237"
anchor = "m2816"
ablations = ["translation", "common", "shuffle", "no_direct"]
methods = ["control", "thin", *keys, *ablations]
contrasts = [(anchor, k) for k in methods if k != anchor] + [("m1280", "m4320")]
lock = trained.parent / "exp_154" / "locked.json"


class Forecast(Experiment):
    probabilistic = True

    def __init__(self, path, idx, genes, arms, seed):
        super().__init__(path, idx, genes, arms)
        self.models = {}
        for k in keys:
            m = load(k, seed, path.name)
            np.testing.assert_array_equal(m.genes, genes)
            assert not np.intersect1d(idx, m.field.codec.model.train["idx"]).size
            self.models[k] = (m, *m.prepare(self.names))

    def generate(self, i, source, draw):
        yield "control", source
        t = source.copy()
        j = self.idx[i]
        t[:, j] = np.random.default_rng(draw).binomial(t[:, j], self.rate[i].clip(0, 1))
        yield "thin", t
        for k, (m, h, d) in self.models.items():
            z = m.coordinates(m.encode(source))
            u = m.transport(z, (h[i], d[i]))
            yield k, m.decode(u, draw)
            if k == anchor:
                middle = z
        m, h, d = self.models[anchor]
        zero = np.zeros_like(h[i])
        for key, ctx in zip(
            ablations,
            ((h[i], d[i]), (zero, d[i]), (h[self.order[i]], d[i]), (h[i], zero)),
            strict=True,
        ):
            method = "translation" if key == "translation" else "pooled"
            y = m.transport(middle, ctx, method)
            yield key, m.decode(y, draw)


def factory(seed):
    return lambda path, idx, genes, arms: Forecast(path, idx, genes, arms, seed)


def assess(seed, panel, workers):
    dest = out / str(seed)
    d = dest / panel

    class Eval(Compare):
        config = keys
        origin = dest

        @staticmethod
        def load(k, d):
            return load(k, seed, d.name)

        @staticmethod
        def variants(k, swap=False):
            yield k, {}

    if not (d / "readout.npz").exists():
        readout(
            panel,
            workers,
            Eval,
            reference,
            [(k, k) for k in keys] if seed == train_seeds[0] else [],
        )
    if not (d / "proper.npz").exists():
        run(panel, root / panel, d, "validation", workers, methods, factory(seed))
    a = np.load(d / "evaluation.npz")
    truth = np.load(reference / panel / "evaluation.npz")
    for tag in ("names", "truth", "idx", "sizes"):
        np.testing.assert_array_equal(a[tag], truth[tag])
    np.testing.assert_array_equal(a["arms"], methods)
    if seed == train_seeds[0]:
        for k in keys:
            i, j = methods.index(k), list(truth["arms"]).index(k)
            np.testing.assert_array_equal(a["hashes"][..., i], truth["hashes"][..., j])
            np.testing.assert_allclose(
                a["scores"][:, i], truth["scores"][:, j], atol=1e-7
            )
    print("verified", seed, panel, flush=True)


def combine(root, role, seeds, names, tests, output, read=True):
    blocks = []
    panels = []
    ids = []
    readout_rows = []
    rid = []
    group = []
    for panel in screens:
        a = [root / str(s) / panel for s in seeds]
        evaluations = [np.load(d / "evaluation.npz") for d in a]
        proper = [np.load(d / "proper.npz") for d in a]
        target = evaluations[0]["names"]
        genes = identify(lock, target, role)
        if panel != "H1":
            ref = np.load(lock.parent.parent / "exp_136" / panel / (role + ".npz"))
            np.testing.assert_array_equal(genes, ref["ens"])
        parts = []
        for e, p in zip(evaluations, proper, strict=True):
            for f in [e, p]:
                np.testing.assert_array_equal(f["arms"], names)
                np.testing.assert_array_equal(f["names"], target)
            np.testing.assert_array_equal(e["truth"], evaluations[0]["truth"])
            parts.append(np.concatenate([e["scores"], p["values"].mean(1)], -1))
        ids.extend(genes)
        blocks.append(np.stack(parts, 1))
        panels.extend([panel] * len(genes))
        if read:
            data = [np.load(d / "readout.npz") for d in a]
            for f in data:
                np.testing.assert_array_equal(f["arms"], keys)
                np.testing.assert_array_equal(f["names"], data[0]["names"])
            rid.extend(identify(lock, data[0]["names"], role))
            group.extend([panel] * len(data[0]["names"]))
            readout_rows.append(np.stack([f["values"].mean(0) for f in data], 1))

    def paired(which, values):
        return Paired(["H1" if x == "H1" else "KOLF" for x in which], values)

    xx = np.concatenate(blocks)
    boot = paired(panels, ids)
    result = dict(
        values=xx,
        targets=ids,
        panels=panels,
        methods=names,
        contrasts=tests,
        seeds=seeds,
        scores=boot.summarize(xx.mean(1)),
        diff=boot.compare(xx.mean(1), names, tests),
        metrics=np.r_[evaluations[0]["metrics"], proper[0]["metrics"]],
        draws=boot.repeats,
    )
    if read:
        b = paired(group, rid)
        vv = np.concatenate(readout_rows)
        pairs = [(keys[1], keys[0]), (keys[1], keys[2]), (keys[0], keys[2])]
        result.update(
            read=vv,
            read_targets=rid,
            read_panels=group,
            read_methods=keys,
            read_scores=b.summarize(vv.mean(1)),
            read_pairs=pairs,
            read_diff=b.compare(vv.mean(1), keys, pairs),
        )
    print("combined", len(ids), len(set(ids)), result["scores"][0, :, 0])
    np.savez(output, **result)


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", 5))
    for s in train_seeds:
        for panel in screens:
            if not sys.argv[1:] or str(s) in sys.argv[1:]:
                assess(s, panel, workers)
    if all(
        (out / str(s) / panel / "proper.npz").exists()
        for s in train_seeds
        for panel in screens
    ):
        combine(
            out, "validation", train_seeds, methods, contrasts, out / "combined.npz"
        )
