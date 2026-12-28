"""Verify whether improvements in the velocity chart transfer to count predictions."""

import os

import numpy as np

from src.cli.pop_fm.exp_127 import training
from src.cli.scp_fm.exp_128 import families, out
from src.cli.scp_fm.score_100 import score_all
from src.cli.scp_fm.score_124 import Shortened, initialize
from src.nn.scp_fm.phi import Phi

controls = [
    "control",
    "thin",
    "flow",
    "tau_u5860",
    "tau_full",
    "tau_linear",
    "tau_nonlinear",
]
methods = [
    "pooled",
    "flow",
    "ot",
    "translation",
    "mean",
    "blind",
    "shuffle",
    "shape_shuffle",
    "independent",
]
labels = controls + ["tau_phi_" + k for k in methods + families[1:]]


class Whole(Shortened):
    def __init__(self, names, idx, arms):
        super().__init__(names, idx, arms)
        self.unified = {}
        self.short_options.update(
            {k: (4, {}) for k in arms if k.startswith("tau_phi_") or k in controls[4:]}
        )
        for chart in families:
            if chart != "root_fixed" and "tau_phi_" + chart not in arms:
                continue
            m = Phi.load(out / chart)
            self.unified[chart] = (m, m.prepare(names))
            if chart == "root_fixed" and "tau_phi_independent" in arms:
                self.ntc_shapes = m.coordinates(training(m.codec)[0])

    def __call__(self, i, seed, source):
        result = super().__call__(i, seed, source)
        primary = self.unified["root_fixed"][0]
        x = primary.encode(source)
        for chart, (m, (c, d)) in self.unified.items():
            z = m.coordinates(x)
            j = m.chart.j + 1
            for k in methods if chart == "root_fixed" else [chart]:
                key = "tau_phi_" + k
                if key not in self.labels:
                    continue
                h = c[i].copy()
                v = z.copy()
                method = k if k in methods[:5] else "pooled"
                if k == "blind":
                    h[:] = 0
                elif k == "shuffle":
                    h[:] = c[self.shuffle[i]]
                elif k == "shape_shuffle":
                    h[j:] = c[self.shuffle[i], j:]
                elif k == "independent":
                    # Use a source-dependent identifier so two replicates draw separately.
                    rng = np.random.default_rng([12812, i, seed, int(source.sum())])
                    v[j:] = self.ntc_shapes[rng.integers(len(self.ntc_shapes)), j:]
                y = m.transport(v, (h, d[i]), method)
                result[key], self.extra[key] = m.lift(y)
        return result


def main():
    initialize("validation", labels, Whole)
    score_all(out, workers=int(os.getenv("WORKERS", "12")))
    with (
        np.load(out / "evaluation.npz") as x,
        np.load(out.parent / "exp_124/evaluation.npz") as y,
    ):
        for k in controls[:4]:
            np.testing.assert_allclose(
                x["values"][..., labels.index(k), :],
                y["values"][..., list(y["arms"]).index(k), :],
                atol=1e-7,
            )
    print("matched controls")


if __name__ == "__main__":
    main()
