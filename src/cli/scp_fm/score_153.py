"""End-to-end ablation with matched counts, references, targets and noise."""

import os
import sys

import numpy as np

from src.cli.pop_fm.exp_152 import out as reduced
from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_153 import budget, labels, out, previous, root
from src.cli.scp_fm.panel_eval import Experiment, run
from src.cli.scp_fm.score_139 import observed
from src.nn.scp_fm.omega import OmegaFlow
from src.nn.scp_fm.psi import AllocatedFlow


class Models(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.models = {}
        for key in arms:
            if key == "chi":
                self.models[key] = self.model
            elif key == "psi":
                self.models[key] = AllocatedFlow.load(previous / path.name / key)
            else:
                self.models[key] = OmegaFlow.load(
                    (out if key in budget else reduced) / path.name / key
                )
        self.ctxs = {k: m.prepare(self.names) for k, m in self.models.items()}

    def generate(self, i, source, draw):
        for key, m in self.models.items():
            c, d = self.ctxs[key]
            z = m.coordinates(m.encode(source))
            y = m.transport(z, (c[i], d[i]))
            yield key, m.decode(y, draw)


def predict(panel, workers):
    scores = run(
        panel, root / panel, out / panel, "validation", workers, labels, Models
    )
    z = np.load(out / panel / "evaluation.npz")
    ref = np.load(previous / panel / "evaluation.npz")
    j = list(ref["arms"]).index("psi")
    np.testing.assert_array_equal(z["hashes"][..., 0], ref["hashes"][..., j])
    np.testing.assert_allclose(scores[:, 0], ref["scores"][:, j], atol=1.0e-7)
    print("verified", panel)


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", "7"))
    for panel in sys.argv[1:] or ["H1", *panels]:
        observed(panel, workers, ["chi", "psi", *budget], out, Models)
        predict(panel, workers)
