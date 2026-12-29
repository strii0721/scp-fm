"""Blind end-to-end evaluation of trained full-state velocity residuals."""

import os

import numpy as np

from src.cli.scp_fm.draw_129 import out
from src.cli.scp_fm.score_100 import score_all, seeds
from src.cli.scp_fm.score_124 import initialize
from src.cli.scp_fm.score_128 import Whole
from src.nn.sc_fm.joint import JointVelocity, NeuralField

controls = ["control", "flow", "tau_phi_pooled", "tau_phi_translation"]
specs = {
    "cfm": ("cfm", "mid"),
    "sec": ("sec", "mid"),
    "cal": ("cal", "mid"),
    "one": ("cal", "one"),
    "tangent": ("cal", "tangent"),
}
labels = controls + ["tau_net_" + k for k in specs]


class Complete(Whole):
    def __init__(self, names, idx, arms):
        super().__init__(names, idx, arms)
        m = self.unified["root_fixed"][0]
        scale = np.load(out / "scale.npy")
        self.neural = {}
        for k, (name, _) in specs.items():
            key = "tau_net_" + k
            if key not in arms:
                continue
            self.short_options[key] = (4, {})
            for s in seeds:
                if (name, s) not in self.neural:
                    net = JointVelocity.load(out / f"{name}_{s}.pt")
                    self.neural[name, s] = NeuralField(m, net, scale)

    def __call__(self, i, seed, source):
        result = super().__call__(i, seed, source)
        m, (c, d) = self.unified["root_fixed"]
        z = m.coordinates(m.encode(source))
        for k, (name, mode) in specs.items():
            key = "tau_net_" + k
            if key not in self.labels:
                continue
            y = self.neural[name, seed].transport(z, (c[i], d[i]), mode)
            result[key], self.extra[key] = m.lift(y)
        return result


def main():
    initialize("validation", labels, Complete)
    score_all(out, workers=int(os.getenv("WORKERS", "10")))
    with (
        np.load(out / "evaluation.npz") as a,
        np.load(out.parent / "exp_128/evaluation.npz") as b,
    ):
        for key in controls:
            np.testing.assert_allclose(
                a["values"][..., labels.index(key), :],
                b["values"][..., list(b["arms"]).index(key), :],
                atol=1e-7,
            )
    print("matched controls")


if __name__ == "__main__":
    main()
