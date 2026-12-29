"""Evaluate multiscale count endpoints without passing target labels to generation."""

import os

import numpy as np

from src.cli.scp_fm.exp_134 import out
from src.cli.scp_fm.score_100 import score_all
from src.cli.scp_fm.score_124 import initialize
from src.cli.scp_fm.score_129 import Complete
from src.nn.scp_fm.chi import LocalFlow

controls = [
    "control",
    "flow",
    "tau_phi_pooled",
    "tau_phi_translation",
    "tau_net_cal",
    "tau_net_one",
]
variants = [
    "pooled",
    "direct",
    "translation",
    "mean",
    "flow",
    "blind",
    "shuffle",
    "shape_shuffle",
    "no_high",
    "no_shape",
    "unfixed",
]
labels = controls + ["tau_chi_" + k for k in variants]


class Multiscale(Complete):
    def __init__(self, names, idx, arms):
        super().__init__(names, idx, arms)
        self.multi = {}
        self.multi_arms = [k for k in variants if "tau_chi_" + k in arms]
        self.short_options.update({"tau_chi_" + k: (4, {}) for k in self.multi_arms})
        for label in ["residual", "direct"]:
            if label == "direct" and "direct" not in self.multi_arms:
                continue
            m = LocalFlow.load(out / label)
            self.multi[label] = (m, m.prepare(names))

    def __call__(self, i, seed, source):
        result = super().__call__(i, seed, source)
        x = self.multi["residual"][0].encode(source)
        for name, (m, (c, d)) in self.multi.items():
            z = m.coordinates(x)
            j = m.chart.j + 1
            for k in self.multi_arms:
                if (k == "direct") != (name == "direct"):
                    continue
                key = "tau_chi_" + k
                h = c[i].copy()
                v = z.copy()
                method = k if k in ("translation", "mean", "flow") else "pooled"
                if k == "blind":
                    h *= 0
                if k == "shuffle":
                    h[:] = c[self.shuffle[i]]
                if k == "shape_shuffle":
                    h[j:] = c[self.shuffle[i], j:]
                y = m.transport(v, (h, d[i]), method)
                if k in ("no_high", "no_shape"):
                    l = m.chart.main if k == "no_high" else j
                    y[l:] = (m.field.mean + h + d[i])[l:]
                result[key], self.extra[key] = m.lift(y, fix=k != "unfixed")
        return result

    def conditioned(self, key, i, seed, r):
        if not key.startswith("tau_chi_"):
            return super().conditioned(key, i, seed, r)
        s = int(np.random.SeedSequence([11220, i, seed, r]).generate_state(1)[0])
        m = self.multi["residual"][0]
        return m.codec.reader(self.extra[key], s)


def main():
    m = initialize("validation", labels, Multiscale)
    from src.cli.scp_fm.score_100 import env, state

    i, seed, r = 0, 17, 0
    rng = np.random.default_rng([10013, i, seed, r])
    source = state["c"][rng.choice(state["ntc"]["validation"], 128, replace=True)]
    d = m(i, seed, source)
    key = "tau_chi_pooled"
    decoder = m.conditioned(key, i, seed, r)
    y = decoder.decode(d[key], 4)
    s = int(np.random.SeedSequence([11220, i, seed, r]).generate_state(1)[0])
    np.testing.assert_array_equal(
        y, m.multi["residual"][0].predict(source, env["names"][i], s)[0]
    )
    print("end to end count equality")
    score_all(out, workers=int(os.getenv("WORKERS", "12")))
    with (
        np.load(out / "evaluation.npz") as a,
        np.load(out.parent / "exp_129/evaluation.npz") as b,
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
