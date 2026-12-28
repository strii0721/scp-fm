"""Compare shape predictions using matched source counts, noise and total sample size."""

import os

import numpy as np

from src.cli.scp_fm.exp_113 import LogModels
from src.cli.scp_fm.exp_113 import out as prev
from src.cli.scp_fm.exp_116 import out
from src.cli.scp_fm.score_100 import env, score_all, start
from src.nn.scp_fm.log_chart import aligned_lift
from src.nn.scp_fm.tau import Tau

labels = [
    "control",
    "flow",
    "rho_log",
    "rho_log_translation",
    "rho_log_pool",
    "tau_identity",
    "tau_hshift",
    "tau_flow",
    "tau_pooled",
    "tau_translation",
    "tau_blind",
    "tau_shuffle",
    "tau_mean",
    "tau_translation_blind",
]


class AllModels(LogModels):
    def __init__(self, names, idx, labels):
        super().__init__(names, idx, labels)
        self.tau = Tau.load(out / "model")
        self.ctx = self.tau.prepare(names)
        self.extra = {}

    def __call__(self, i, seed, source):
        result = super().__call__(i, seed, source)
        self.extra.clear()
        m = self.tau
        x = m.encode(source)
        k = m.model.codec.width
        c, d, e = self.ctx
        j = self.shuffle[i]
        for key, method, hm, query in [
            ("tau_identity", "flow", "identity", i),
            ("tau_hshift", "flow", "translation", i),
            ("tau_flow", "flow", "flow", i),
            ("tau_pooled", "pooled", "pooled", i),
            ("tau_translation", "translation", "translation", i),
            ("tau_blind", "flow", "flow", None),
            ("tau_shuffle", "flow", "flow", j),
            ("tau_mean", "mean", "mean", i),
            ("tau_translation_blind", "translation", "translation", None),
            ("tau_pooled_blind", "pooled", "pooled", None),
            ("tau_pooled_shuffle", "pooled", "pooled", j),
        ]:
            if key not in self.labels:
                continue
            context = (
                (c[query], d[i], e[query])
                if query is not None
                else (c[i] * 0, d[i], e[i] * 0)
            )
            y = m.transport(
                x,
                context,
                method,
                hm,
                self.reduced if method == "pooled" else m.model.flow,
            )
            self.extra[key] = y[k:]
            result[key] = aligned_lift(m.model.codec, y[:k])
        return result

    def conditioned(self, key, i, seed, r):
        s = int(np.random.SeedSequence([11220, i, seed, r]).generate_state(1)[0])
        return self.tau.hist.decoder(
            self.tau.readout, self.tau.model.codec.basis, self.extra[key], 128, s
        )


def initialize(role="validation", arms=labels):
    start(role=role, arms=arms)
    model = AllModels(env["names"], env["idx"], arms)
    env["populations"] = model
    env["anonymous"] = model.decoder
    env["conditioned"] = model.conditioned
    env["extras"] = ["fraction_detected_w2", "standardized_slices", "tail_2_5"]


def main():
    initialize()
    score_all(out, workers=int(os.getenv("WORKERS", "12")))
    with np.load(out / "evaluation.npz") as x, np.load(prev / "evaluation.npz") as y:
        for k in set(y["arms"]) & set(x["arms"]):
            np.testing.assert_allclose(
                x["values"][..., labels.index(k), :],
                y["values"][..., list(y["arms"]).index(k), :],
                atol=1e-7,
            )
    print("matched controls")


if __name__ == "__main__":
    main()
