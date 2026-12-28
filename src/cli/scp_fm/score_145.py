"""Matched single-cell and population endpoint prediction. All groups use the same 128 inputs."""

import os
import sys

import numpy as np

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_143 import out as previous
from src.cli.scp_fm.exp_143 import root
from src.cli.scp_fm.exp_145 import out
from src.cli.scp_fm.panel_eval import Experiment, run
from src.nn.sc_fm.single import CellCFM
from src.nn.scp_fm.psi import AllocatedFlow

labels = [
    "control",
    "thin",
    "psi",
    "translation",
    "random",
    "ot",
    "independent",
    "random_pool",
    "ot_pool",
    "translation_link",
    "random_link",
    "ot_link",
    "random_pool_link",
    "ot_pool_link",
]


class Single(Experiment):
    def __init__(self, path, idx, genes, keys):
        super().__init__(path, idx, genes, keys)
        self.psi = AllocatedFlow.load(previous / path.name / "psi")
        self.c = self.psi.prepare(self.names)
        self.single = CellCFM.load(out / path.name / "cell.npz")
        np.testing.assert_array_equal(genes, self.single.genes)
        self.shifts = self.single.prepare(self.names)

    def generate(self, i, source, draw):
        ctx = tuple(v[i] for v in self.shifts)
        for k in self.arms:
            if k == "control":
                yield k, source
            elif k == "thin":
                x = source.copy()
                j = self.idx[i]
                x[:, j] = np.random.default_rng(draw).binomial(
                    source[:, j], self.rate[i].clip(0, 1)
                )
                yield k, x
            elif k == "psi":
                z = self.psi.coordinates(self.psi.encode(source))
                y = self.psi.transport(z, tuple(v[i] for v in self.c))
                yield k, self.psi.decode(y, draw)
            else:
                parts = k.split("_")
                yield (
                    k,
                    self.single.generate(
                        source, ctx, draw, parts[0], "pool" in parts, "link" in parts
                    ),
                )


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        scores = run(
            panel,
            root / panel,
            out / panel,
            "validation",
            int(os.getenv("WORKERS", "5")),
            labels,
            Single,
        )
        a = np.load(out / panel / "evaluation.npz")
        b = np.load(previous / panel / "evaluation.npz")
        for k in ["control", "thin", "psi"]:
            i = labels.index(k)
            j = list(b["arms"]).index(k)
            np.testing.assert_array_equal(a["hashes"][..., i], b["hashes"][..., j])
            np.testing.assert_allclose(scores[:, i], b["scores"][:, j], atol=1e-7)
        print(panel, "matched population references")
