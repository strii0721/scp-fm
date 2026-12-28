"""Test the source-specific discrete information in a prediction, not a round trip."""

import numpy as np

from src.cli.scp_fm.exp_102 import CenteredModel
from src.cli.scp_fm.exp_102 import out as centered
from src.cli.scp_fm.score_100 import env, score_all, start

out = centered.parent / "exp_106"
labels = [
    "control",
    "thin",
    "flow",
    "common",
    "robust_mean_blind",
    "robust_mean",
    "robust_translation_blind",
    "robust_translation",
    "robust_blind",
    "robust",
    "robust_no_shape",
    "innovation_mean",
    "innovation_translation",
    "innovation_flow",
]


class Comparison(CenteredModel):
    def __call__(self, i, seed, x):
        u = self.chart.convert(x)
        m = self.models["robust"]
        result = {}
        for method, label in [
            ("mean", "robust_mean"),
            ("translation", "robust_translation"),
            ("flow", "robust"),
        ]:
            for suffix, delta in [("_blind", None), ("", self.delta[i])]:
                result[label + suffix] = self.chart.convert(
                    m.predict(u, delta, method), True
                )
        result["common"] = result["robust_mean_blind"]
        for k, v in [
            ("mean", "robust_mean"),
            ("translation", "robust_translation"),
            ("flow", "robust"),
        ]:
            result["innovation_" + k] = result[v]
        return result


if __name__ == "__main__":
    start(arms=labels)
    env["extend"] = Comparison(env["predictor"], env["idx"])
    score_all(out, workers=14)
    with (
        np.load(centered / "evaluation.npz") as base,
        np.load(out / "evaluation.npz") as data,
    ):
        for label in set(labels) & set(base["arms"]):
            np.testing.assert_allclose(
                data["values"][..., labels.index(label), :],
                base["values"][..., list(base["arms"]).index(label), :],
                atol=1e-7,
            )
    print("paired baseline match")
