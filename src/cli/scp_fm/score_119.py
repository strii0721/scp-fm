"""Apply the same conditioning, noise, decoder family and evaluation budget to all endpoints."""

import os

import numpy as np

from src.cli.scp_fm.exp_119 import kinds, out, prev
from src.cli.scp_fm.score_100 import env, score_all, start
from src.cli.scp_fm.score_117 import Changed
from src.nn.pop_fm.beta.histograms import Histograms
from src.nn.pop_fm.beta.histograms.comparators import Regression
from src.nn.scp_fm.alternate import Alternative, encode
from src.nn.scp_fm.log_chart import aligned_lift

labels = [
    "control",
    "thin",
    "flow",
    "tau_direct",
    "tau_float",
    "tau_move",
    "tau_float_blind",
    "tau_float_shuffle",
] + ["tau_" + k + suffix for k in kinds for suffix in ("", "_translation")]


class Compared(Changed):
    def __init__(self, names, idx, arms):
        super().__init__(names, idx, arms)
        self.h = Histograms.load(prev / "factors.npz")
        use = [k for k in kinds if any(a.startswith("tau_" + k) for a in arms)]
        self.codecs = {k: Regression.load(prev / f"{k}.npz") for k in use}
        self.ops = {k: Alternative.load(out / f"{k}.npz") for k in use}
        self.alt = {
            k: self.ops[k].prepare(self.tau.model, idx, self.codecs[k]) for k in use
        }

    def __call__(self, i, seed, source):
        result = super().__call__(i, seed, source)
        t = self.tau
        b = t.model.codec
        x = t.encode(source)
        c, _, h = self.ctx
        d = self.changed[1]
        for key, method, j in [
            ("tau_float", "pooled", i),
            ("tau_float_blind", "pooled", None),
            ("tau_float_shuffle", "pooled", self.shuffle[i]),
            ("tau_move", "translation", i),
            ("tau_center", "mean", i),
            ("tau_full_flow", "flow", i),
        ]:
            if key not in self.labels:
                continue
            ctx = (c[j], d[i], h[j]) if j is not None else (c[i] * 0, d[i], h[i] * 0)
            y = t.transport(
                x,
                ctx,
                method,
                operator=self.reduced if method == "pooled" else t.model.flow,
            ).astype("f")
            self.extra[key] = y[b.width :]
            result[key] = aligned_lift(b, y[: b.width].astype(float))
        obs = encode(source, self.h, b, self.codecs)
        for kind, model in self.codecs.items():
            op = self.ops[kind]
            v, w = self.alt[kind]
            for suffix, method in [
                ("", "pooled"),
                ("_translation", "translation"),
                ("_blind", "pooled"),
            ]:
                key = "tau_" + kind + suffix
                if key not in self.labels:
                    continue
                shift = w[i] if suffix == "_blind" else v[i] + w[i]
                y = op.transport(obs[kind], shift, method)
                if kind == "linear":
                    y[b.depth_index :] = y[b.depth_index :].clip(0, 9.211)
                elif kind == "full":
                    y = y.clip(0, 9.211)
                result[key], self.extra[key], _ = model.lift(y, b)
        return result


def initialize(role="validation", arms=labels, factory=Compared):
    start(role=role, arms=arms)
    model = factory(env["names"], env["idx"], arms)
    env.update(
        populations=model,
        anonymous=model.decoder,
        conditioned=model.conditioned,
        extras=["fraction_detected_w2", "standardized_slices", "tail_2_5"],
    )
    return model


def main():
    initialize()
    score_all(out, workers=int(os.getenv("WORKERS", "10")))
    with (
        np.load(out / "evaluation.npz") as x,
        np.load(out.parent / "exp_117/evaluation.npz") as y,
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
