import os
import sys

import numpy as np

from src.cli.pop_fm.exp_152 import label, layouts, out, previous
from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.panel_eval import Experiment
from src.cli.scp_fm.score_139 import observed
from src.nn.scp_fm.omega import OmegaFlow
from src.nn.scp_fm.psi import AllocatedFlow

keys = ["chi", "psi", *[label(*s) for s in layouts]]


class Models(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.models = dict(
            chi=self.model, psi=AllocatedFlow.load(previous / path.name / "psi")
        )
        for k in arms[2:]:
            self.models[k] = OmegaFlow.load(out / path.name / k)


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        observed(panel, int(os.getenv("WORKERS", "6")), keys, out, Models)
        a = np.load(out / panel / "readout.npz")
        b = np.load(previous / panel / "readout.npz")
        np.testing.assert_allclose(
            a["values"][:, :, :2], b["values"][:, :, :2], atol=1.0e-7
        )
        print("verified", panel)
