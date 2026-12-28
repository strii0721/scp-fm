"""Only the off-target conditional drift changes across these arms."""

import os
import sys

import numpy as np

from src.cli.scp_fm.exp_197 import arms, base, load, out, panels, root
from src.cli.scp_fm.panel_eval import Experiment, run


class Compare(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.m = load("base", base / path.name)
        a = np.load(out / path.name / "directions.npz")
        np.testing.assert_array_equal(self.names, a["names"])
        np.testing.assert_array_equal(arms, a["arms"])
        self.c = a["effect"]
        self.d = a["direct"]
        c, d = self.m.prepare(self.names)
        np.testing.assert_array_equal(c, self.c[1])
        np.testing.assert_array_equal(d, self.d)

    def generate(self, i, source, draw):
        z = self.m.coordinates(self.m.encode(source))
        for key, c in zip(self.arms, self.c, strict=True):
            y = self.m.transport(z, (c[i], self.d[i]))
            yield key, self.m.decode(y, draw)


def evaluate(panel, workers):
    dest = out / panel
    run(panel, root / panel, dest, "validation", workers, arms, Compare)
    f = np.load(dest / "evaluation.npz")
    b = np.load(base / panel / "evaluation.npz")
    j = list(b["arms"]).index("base")
    np.testing.assert_array_equal(f["hashes"][..., 1], b["hashes"][..., j])
    np.testing.assert_allclose(f["scores"][:, 1], b["scores"][:, j], atol=1e-7)
    print(panel, "verified")


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        evaluate(panel, int(os.getenv("WORKERS", 5)))
