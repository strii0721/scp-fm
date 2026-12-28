"""Forecast unseen counts under identical condition information and different velocity fields."""

import os
import sys

import numpy as np

from src.cli.scp_fm.exp_200 import (
    Transport,
    load,
    original,
    out,
    panels,
    root,
    variants,
)
from src.cli.scp_fm.panel_eval import Experiment, run


class Compare(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.m = load("base", original / path.name)
        self.c, self.d = self.m.prepare(self.names)
        self.operators = {
            key: Transport.load(out / path.name / f"{key}.npz") for key in variants[1:]
        }

    def generate(self, i, source, draw):
        m = self.m
        z = m.coordinates(m.encode(source))
        ctx = self.c[i], self.d[i]
        drift = m.field.mean + self.c[i] + self.d[i]
        yield "base", m.decode(m.transport(z, ctx), draw)
        for key, op in self.operators.items():
            y = op.apply(z, drift)
            if key == "translation":
                np.testing.assert_allclose(
                    y, m.transport(z, ctx, "translation"), atol=1.0e-6
                )
            yield key, m.decode(y, draw)


def predict(panel):
    dest = out / panel
    run(
        panel,
        root / panel,
        dest,
        "validation",
        int(os.getenv("WORKERS", 4)),
        variants,
        Compare,
    )
    f = np.load(dest / "evaluation.npz")
    b = np.load(original / panel / "evaluation.npz")
    j = list(b["arms"]).index("base")
    np.testing.assert_array_equal(f["hashes"][..., 0], b["hashes"][..., j])
    np.testing.assert_allclose(f["scores"][:, 0], b["scores"][:, j], atol=1.0e-7)
    print(panel, "verified")


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        predict(panel)
