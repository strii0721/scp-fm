"""Use frozen coefficients for conditional signal recovery and matched predictions."""

import hashlib
import json
import os
import sys

import numpy as np

from src.cli.scp_fm.exp_147 import out as samples
from src.cli.scp_fm.exp_155 import labels, out, panels, previous, root
from src.cli.scp_fm.panel_eval import Experiment, run
from src.nn.scp_fm.psi import AllocatedFlow


def check():
    locked = json.loads((out / "freeze.json").read_text())
    for panel in panels:
        value = hashlib.sha256((out / panel / "condition.npz").read_bytes()).hexdigest()
        assert value == locked[panel]["digest"]


class Conditional(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        panel = path.name
        self.m = AllocatedFlow.load(previous / panel / "psi")
        u = np.load(out / panel / "condition.npz")
        np.testing.assert_array_equal(self.names, u["names"])
        np.testing.assert_array_equal(u["arms"], arms)
        self.c = u["indirect"]
        self.d = u["direct"]

    def generate(self, i, source, draw):
        z = self.m.coordinates(self.m.encode(source))
        for k, c in zip(self.arms, self.c, strict=True):
            y = self.m.transport(z, (c[i], self.d[i]))
            yield k, self.m.decode(y, draw)


def endpoint(panel):
    m = AllocatedFlow.load(previous / panel / "psi")
    u = np.load(out / panel / "condition.npz")
    r = np.load(samples / panel / "validation.npz")
    np.testing.assert_array_equal(r["names"], u["names"])
    x = r["targets"].mean(1, dtype=float) - m.field.mean - u["direct"]
    h = u["indirect"].transpose(1, 0, 2)
    s = list(m.chart.sections) + [np.arange(m.chart.j + 1, m.width), np.arange(m.width)]

    def gain(j):
        y = x[:, None, j]
        a = h[:, :, j]
        return np.stack(
            [
                np.sum(y * a, axis=-1),
                np.sum(a * a, axis=-1),
                np.sum(a * (2 * y - a), axis=-1),
            ],
            axis=-1,
        )

    v = np.stack([gain(j) for j in s], axis=-2)
    np.savez(
        out / panel / "validation.npz",
        gain=v,
        names=u["names"],
        arms=labels,
        blocks=["genes", "pc", "depth", "covariance", "higher", "shape", "all"],
        metrics=["dot", "power", "gain"],
    )
    print(panel, "gain", v[:, :, -1, -1].mean(0).round(6))


if __name__ == "__main__":
    check()
    targets = sys.argv[1:] or panels
    for panel in targets:
        endpoint(panel)
    for panel in targets:
        run(
            panel,
            root / panel,
            out / panel,
            "validation",
            int(os.getenv("WORKERS", "6")),
            labels,
            Conditional,
        )
        a = np.load(out / panel / "evaluation.npz")
        ref = np.load(previous / panel / "evaluation.npz")
        for k in ["psi", "common"]:
            i = labels.index(k)
            j = list(ref["arms"]).index(k)
            np.testing.assert_array_equal(a["hashes"][..., i], ref["hashes"][..., j])
            np.testing.assert_allclose(
                a["scores"][:, i], ref["scores"][:, j], atol=1.0e-7
            )
        print("verified", panel)
