"""Paired prediction from count populations via the four compact velocity models."""

import os

import numpy as np

from src.cli.scp_fm.exp_124 import out, widths
from src.cli.scp_fm.score_100 import env, score_all
from src.cli.scp_fm.score_119 import Compared
from src.cli.scp_fm.score_119 import initialize as initialize_previous
from src.nn.scp_fm.population import shrink
from src.nn.scp_fm.upsilon import Upsilon

keys = ["tau_u" + str(w) for w in widths]
variants = [
    "tau_u2",
    "tau_u8",
    "tau_u_blind",
    "tau_u_shuffle",
    "tau_u_translation",
    "tau_u_flow",
    "tau_u_mean",
]
labels = ["control", "thin", "flow", "tau_float", "tau_four"] + keys + variants


class Shortened(Compared):
    def __init__(self, names, idx, arms):
        super().__init__(names, idx, arms)
        if "tau_four" in arms and "tau_float" not in arms:
            raise ValueError("tau_four requires the same two-sweep control")
        self.short = {}
        self.shifts = {}
        self.pooled_ops = {}
        for w, key in zip(widths, keys, strict=True):
            if key in arms or (w == 5860 and any(k in arms for k in variants)):
                m = Upsilon.load(out / str(w))
                self.short[key] = m
                self.shifts[key] = m.prepare(names)
                self.pooled_ops[key] = shrink(m.model.flow, 0.5)
        self.short_options = {k: (4, {}) for k in keys + variants + ["tau_four"]}
        self.short_options["tau_u2"] = (2, {})
        self.short_options["tau_u8"] = (8, {"strata": "overlap"})

    def __call__(self, i, seed, source):
        result = super().__call__(i, seed, source)
        if "tau_four" in self.labels:
            result["tau_four"] = result["tau_float"]
            self.extra["tau_four"] = self.extra["tau_float"]
        for key, m in self.short.items():
            x = m.encode(source)
            c, d, h = self.shifts[key]
            methods = [(key, "pooled", i)]
            if m.width == 5860:
                methods += [
                    ("tau_u_blind", "pooled", None),
                    ("tau_u_shuffle", "pooled", self.shuffle[i]),
                    ("tau_u_translation", "translation", i),
                    ("tau_u_mean", "mean", i),
                    ("tau_u_flow", "flow", i),
                ]
            for k, method, q in methods:
                if k not in self.labels and k != key:
                    continue
                ctx = (
                    (c[q], d[i], h[q])
                    if q is not None
                    else (0.0 * c[i], d[i], 0.0 * h[i])
                )
                y = m.transport(
                    x,
                    ctx,
                    method,
                    self.pooled_ops[key] if method == "pooled" else m.model.flow,
                )
                result[k], self.extra[k] = m.lift(y)
            if m.width == 5860:
                for alt in ["tau_u2", "tau_u8"]:
                    if alt in self.labels:
                        result[alt], self.extra[alt] = result[key], self.extra[key]
        return result


def initialize(role="validation", arms=labels, factory=Shortened):
    m = initialize_previous(role, arms, factory)
    env["readout_options"] = m.short_options
    return m


def main():
    initialize()
    score_all(out, workers=int(os.getenv("WORKERS", "12")))
    with (
        np.load(out / "evaluation.npz") as x,
        np.load(out.parent / "exp_119/evaluation.npz") as y,
    ):
        for k in set(y["arms"]) & set(x["arms"]):
            np.testing.assert_allclose(
                x["values"][..., labels.index(k), :],
                y["values"][..., list(y["arms"]).index(k), :],
                atol=1e-7,
            )
    print("matched controls")


if __name__ == "__main__":
    main()
