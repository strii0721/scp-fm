"""Unseen count prediction and disjoint endpoint comparisons for all controls."""

import os
import sys

import numpy as np

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_143 import arms, out, root
from src.cli.scp_fm.panel_eval import Experiment, run
from src.cli.scp_fm.score_139 import observed
from src.nn.scp_fm.comparisons import GlobalFlow
from src.nn.scp_fm.psi import AllocatedFlow

known = ["chi", "psi", *arms]
labels = ["control", "thin", *known, "translation", "common", "no_shape", "marginal"]


class Matched(Experiment):
    def __init__(self, path, idx, genes, keys):
        super().__init__(path, idx, genes, keys)
        self.load_models(out / path.name)

    def load_models(self, d):
        m = AllocatedFlow.load(d / "psi")
        self.models = {"chi": self.model, "psi": m}
        np.testing.assert_array_equal(self.model.genes, m.genes)
        for k in arms:
            if k in self.arms:
                self.models[k] = GlobalFlow.load(d / k, m)
        self.contexts = {k: v.prepare(self.names) for k, v in self.models.items()}

    def generate(self, i, source, draw):
        for k in self.arms:
            if k == "control":
                yield k, source
            elif k == "thin":
                sub = source.copy()
                j = self.idx[i]
                sub[:, j] = np.random.default_rng(draw).binomial(
                    source[:, j], self.rate[i].clip(0, 1)
                )
                yield k, sub
            elif k in self.models:
                m = self.models[k]
                z = m.coordinates(m.encode(source))
                c, d = self.contexts[k]
                y = m.transport(z, (c[i], d[i]))
                yield k, m.decode(y, draw)
            else:
                m = self.models["psi"]
                z = m.coordinates(m.encode(source))
                c, d = self.contexts["psi"]
                ctx = (c[i] if k != "common" else np.zeros_like(c[i]), d[i])
                y = m.transport(
                    z, ctx, "translation" if k == "translation" else "pooled"
                )
                if k == "marginal":
                    full, h = m.lift(y)
                    # Exact same marginal initializer; skip all covariance exchanges.
                    a = m.codec.reader(h, draw).marginal(full)
                    if a.shape[1] == len(m.genes) + 1:
                        a = a[:, :-1]
                    yield k, a
                else:
                    if k == "no_shape":
                        j = m.chart.j + 1
                        y[j:] = (m.field.mean + c[i] + d[i])[j:]
                    elif k not in ("common", "translation"):
                        raise ValueError(k)
                    yield k, m.decode(y, draw)


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", "10"))
    for panel in sys.argv[2:] or ["H1", *panels]:
        if sys.argv[1:2] == ["known"]:
            observed(panel, workers, known, out, Matched)
        else:
            scores = run(
                panel, root / panel, out / panel, "validation", workers, labels, Matched
            )
            a = np.load(out / panel / "evaluation.npz")
            b = np.load(root / panel / "evaluation.npz")
            for k in ["control", "thin", "chi"]:
                i = labels.index(k)
                j = list(b["arms"]).index(k)
                np.testing.assert_array_equal(a["hashes"][..., i], b["hashes"][..., j])
                np.testing.assert_allclose(scores[:, i], b["scores"][:, j], atol=1.0e-7)
            print(panel, "all baseline hashes match")
