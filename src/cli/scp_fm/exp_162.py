"""Ablate transported count profiles and the act of reading them out."""

import os
import sys

import numpy as np

from src.cli.pop_fm.exp_161 import keys, load, previous, root
from src.cli.pop_fm.exp_161 import out as models
from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.panel_eval import Experiment, run
from src.nn.pop_fm.beta.compact.switches import adjust
from src.nn.scp_fm.composition import ProfileFlow

out = root.parent / "exp_162"
arms = []
for key in keys:
    if key.startswith(("comp", "waves")):
        if key.endswith("5158"):
            arms.append(key + "_off")
        arms.append(key + "_light")
    arms.append(key)


class Predict(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.models = {k: load(k, models / path.name) for k in keys}
        self.context = {k: m.prepare(self.names) for k, m in self.models.items()}

    def generate(self, i, source, draw):
        for name, m in self.models.items():
            v = m.coordinates(m.encode(source))
            c, d = self.context[name]
            y = m.transport(v, (c[i], d[i]))
            if not isinstance(m, ProfileFlow):
                yield name, m.decode(y, draw)
                continue
            initial = m.decode(y, draw, strength=0.0)
            if name + "_off" in self.arms:
                yield name + "_off", initial
            op = m.chart.profile
            basis = m.field.codec.model.codec.basis
            profile = m.profile_at(y)
            for suffix, strength in [("_light", 0.1), ("", 1.0)]:
                sample = adjust(initial, basis.axes, op, profile, draw, strength)[0]
                yield name + suffix, sample


def evaluate(panel):
    path = out / panel
    path.mkdir(exist_ok=True, parents=True)
    scores = run(
        panel,
        root / panel,
        path,
        "validation",
        int(os.getenv("WORKERS", 6)),
        arms,
        Predict,
    )
    z = np.load(path / "evaluation.npz")
    ref = np.load(previous / panel / "evaluation.npz")
    j = list(ref["arms"]).index("psi")
    np.testing.assert_array_equal(z["hashes"][..., 0], ref["hashes"][..., j])
    np.testing.assert_allclose(scores[:, 0], ref["scores"][:, j], atol=1.0e-7)
    print("verified", panel, flush=True)


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        evaluate(panel)
