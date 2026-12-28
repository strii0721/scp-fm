"""Compare allocated fields and enforce the earlier baseline count checks."""

import os
import sys

import numpy as np

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_141 import keys, orthogonal, out, root
from src.cli.scp_fm.panel_eval import Experiment, run
from src.cli.scp_fm.score_139 import Five, observed
from src.nn.scp_fm.psi import AllocatedFlow


class Fields(Five):
    def __init__(self, path, idx, genes, arms):
        Experiment.__init__(self, path, idx, genes, arms)
        self.models = {"chi": self.model}
        for k in arms[1:]:
            if k.endswith("_ortho"):
                self.models[k] = orthogonal(self.models[k.split("_")[0]])
            else:
                self.models[k] = AllocatedFlow.load(out / path.name / k)
        self.c = {k: m.prepare(self.names) for k, m in self.models.items()}


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", "10"))
    for panel in sys.argv[2:] or ["H1", *panels]:
        if sys.argv[1:2] == ["known"]:
            observed(panel, workers, keys, out, Fields)
        else:
            scores = run(
                panel, root / panel, out / panel, "validation", workers, keys, Fields
            )
            a = np.load(out / panel / "evaluation.npz")
            b = np.load(root / panel / "evaluation.npz")
            j = list(b["arms"]).index("chi")
            np.testing.assert_array_equal(a["hashes"][..., 0], b["hashes"][..., j])
            np.testing.assert_allclose(scores[:, 0], b["scores"][:, j], atol=1e-7)
            print(panel, "all baseline hashes match")
