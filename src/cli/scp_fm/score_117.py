"""Attribute prediction differences to direct versus indirect condition information."""

import json
import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.score_096 import state
from src.cli.scp_fm.exp_117 import out, prev
from src.cli.scp_fm.score_100 import env, score_all, start
from src.cli.scp_fm.score_116 import AllModels
from src.nn.scp_fm.log_chart import aligned_lift
from src.nn.scp_fm.response import condition_predictions
from src.nn.scp_fm.tau import logratio

labels = [
    "control",
    "flow",
    "tau_pooled",
    "tau_translation",
    "tau_new",
    "tau_direct",
    "tau_indirect",
    "tau_control",
    "tau_new_blind",
    "tau_new_shuffle",
    "tau_new_translation",
]
diagnostic = [
    "control",
    "flow",
    "tau_pooled",
    "tau_new",
    "tau_new_blind",
    "tau_centroid",
    "tau_centroid_translation",
]


class Changed(AllModels):
    def __init__(self, names, idx, arms):
        super().__init__(names, idx, arms)
        choice = json.loads((out / "choice.json").read_text())
        q = np.load(out / "cv.npz")["q"]
        self.changed = condition_predictions(self.tau, names, idx, q, choice)
        self.control = condition_predictions(self.tau, names, idx, q, choice, "control")
        self.reference = None

    def __call__(self, i, seed, source):
        result = super().__call__(i, seed, source)
        t = self.tau
        x = t.encode(source)
        k = t.model.codec.width
        c, d, h = self.changed
        co, do, ho = self.ctx
        j = self.shuffle[i]
        shifts = {
            "tau_new": (c[i], d[i], h[i]),
            "tau_direct": (co[i], d[i], ho[i]),
            "tau_indirect": (c[i], do[i], h[i]),
            "tau_control": tuple(z[i] for z in self.control),
            "tau_new_blind": (c[i] * 0, d[i], h[i] * 0),
            "tau_new_shuffle": (c[j], d[i], h[j]),
            "tau_new_translation": (c[i], d[i], h[i]),
        }
        if self.reference is not None:
            m, e = self.reference[i]
            shifts["tau_centroid"] = shifts["tau_centroid_translation"] = (m, m * 0, e)
        for key, context in shifts.items():
            if key not in self.labels:
                continue
            method = "translation" if key.endswith("translation") else "pooled"
            y = t.transport(x, context, method, operator=self.reduced)
            self.extra[key] = y[k:]
            result[key] = aligned_lift(t.model.codec, y[:k])
        return result


def initialize(role="validation", arms=labels):
    start(role=role, arms=arms)
    model = Changed(env["names"], env["idx"], arms)
    env["populations"] = model
    env["anonymous"] = model.decoder
    env["conditioned"] = model.conditioned
    env["extras"] = ["fraction_detected_w2", "standardized_slices", "tail_2_5"]
    return model


def fit_center(i):
    t = env["populations"].tau
    rng = np.random.default_rng([11750, i])
    ref = env["reference_ids"][i]
    x = np.stack(
        [t.encode(state["ref"][rng.choice(ref, 128, replace=True)]) for _ in range(8)]
    )
    f = t.model.flow
    h = t.model.codec.width
    return f.coordinates(t.model.chart.convert(x[:, :h])).mean(0) - f.mean, logratio(
        x[:, h:]
    ).mean(0) - t.shape.mean


def positive():
    model = initialize(arms=diagnostic)
    reference = []
    dest = out / "reference"
    dest.mkdir(exist_ok=True, parents=True)
    assignments = {}
    for i, t in enumerate(env["names"]):
        rng = np.random.default_rng([11751, i])
        a, b = np.array_split(rng.permutation(state["targets"][t]), 2)
        assert len(a) > 0 and len(b) > 0 and not np.intersect1d(a, b).size
        state["targets"][t] = b
        reference.append(a)
        assignments[f"ref_{i}"] = a
        assignments[f"eval_{i}"] = b
    np.savez(dest / "split.npz", names=env["names"], **assignments)
    env["reference_ids"] = reference
    with get_context("fork").Pool(6) as pool:
        model.reference = pool.map(fit_center, range(len(reference)))
    print("fitted references")
    # Force truth to be recomputed from only the held-out half after generation.
    env["recompute"] = True
    score_all(dest, workers=int(os.getenv("WORKERS", "8")))


if __name__ == "__main__":
    if "diagnostic" in sys.argv:
        positive()
    else:
        initialize()
        score_all(out, workers=int(os.getenv("WORKERS", "10")))
        with (
            np.load(out / "evaluation.npz") as x,
            np.load(prev / "evaluation.npz") as y,
        ):
            for k in set(y["arms"]) & set(x["arms"]):
                np.testing.assert_allclose(
                    x["values"][..., labels.index(k), :],
                    y["values"][..., list(y["arms"]).index(k), :],
                    atol=1e-7,
                )
        print("matched controls")
