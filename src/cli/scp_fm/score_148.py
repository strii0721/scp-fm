"""Use the same count decoder and matched reference batches for each velocity loss."""

import os
import sys
from functools import partial

import numpy as np
import torch

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_143 import root
from src.cli.scp_fm.exp_148 import cfg, out, previous
from src.cli.scp_fm.panel_eval import Experiment, run
from src.nn.sc_fm.joint import NeuralField
from src.nn.sc_fm.structured import Structured
from src.nn.scp_fm.psi import AllocatedFlow

labels = (
    ["psi"] + cfg["modes"] + ["one_" + k for k in cfg["modes"] if k.startswith("sec")]
)


class Trained(Experiment):
    def __init__(self, path, idx, genes, keys, seed=17, models=out):
        super().__init__(path, idx, genes, keys)
        self.psi = AllocatedFlow.load(previous / path.name / "psi")
        self.c = self.psi.prepare(self.names)
        self.fields = {}
        for key in keys:
            k = key.removeprefix("one_")
            if k == "psi" or k in self.fields:
                continue
            op, scale = Structured.load(models / path.name / f"{k}_{seed}" / "model.pt")
            self.fields[k] = NeuralField(self.psi.field, op, scale)

    def generate(self, i, source, draw):
        z = self.psi.coordinates(self.psi.encode(source))
        ctx = tuple(v[i] for v in self.c)
        for key in self.arms:
            if key == "psi":
                y = self.psi.transport(z, ctx)
            else:
                k = key.removeprefix("one_")
                mode = "one" if key.startswith("one_") else "mid"
                y = self.fields[k].transport(z, ctx, mode, 16)
            yield key, self.psi.decode(y, draw)


def evaluate(panel, seed, models=out):
    dest = models / panel / f"eval_{seed}"
    scores = run(
        panel,
        root / panel,
        dest,
        "validation",
        int(os.getenv("WORKERS", "8")),
        labels,
        partial(Trained, seed=seed, models=models),
    )
    ref = np.load(previous / panel / "evaluation.npz")
    a = np.load(dest / "evaluation.npz")
    j = list(ref["arms"]).index("psi")
    np.testing.assert_array_equal(a["hashes"][..., 0], ref["hashes"][..., j])
    np.testing.assert_allclose(scores[:, 0], ref["scores"][:, j], atol=1e-7)
    print("verified", panel, seed)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for panel in sys.argv[1:] or ["H1", *panels]:
        for seed in cfg["seeds"]:
            evaluate(panel, seed)
