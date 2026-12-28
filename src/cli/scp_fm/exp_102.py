"""Compare within-condition statistical flows on official validation data."""

import numpy as np

from src.cli.scp_fm.exp_100 import out as trained
from src.cli.scp_fm.exp_100 import prep
from src.cli.scp_fm.score_100 import env, score_all, start
from src.nn.sc_fm.nu_condition import predict
from src.nn.sc_fm.nu_covariance import Within, adjust, robust_weights
from src.nn.sc_fm.nu_flow import AffineFlow
from src.nn.scp_fm.nu import Predictor

out = trained.parent / "exp_102"
labels = [
    "flow",
    "centered",
    "centered_no_shape",
    "center_translation",
    "center_mean",
    "center075",
    "center050",
    "robust",
    "robust_no_shape",
    "robust_translation",
    "robust_mean",
    "robust_blind",
    "robust075",
    "robust050",
]


def train():
    p = Predictor.load(trained)
    out.mkdir(parents=True, exist_ok=True)
    a, base = [dict(np.load(prep / f"{k}.npz")) for k in ["train", "base"]]
    chart = Within(p.codec)
    f, y = AffineFlow.fit(chart, a["z"], base["base"], base["z"], a["idx"])
    z = chart.take(a["z"])[:, 0]
    weights = robust_weights(z[:, len(chart.indices) : chart.depth_index])
    location = f.coordinates(weights @ z)
    check = p.codec.take(a["z"][:, 0])
    np.testing.assert_allclose(
        chart.convert(chart.convert(check), True), check, atol=1e-7
    )
    f.save(out / "flow.npz")
    np.savez(out / "adjust.npz", y=y, location=location, weights=weights)
    print(
        "tail",
        f.tail,
        "effective conditions",
        1 / (weights @ weights),
        "center shift",
        np.linalg.norm(location - f.mean),
    )


class CenteredModel:
    def __init__(self, p, idx):
        self.chart = Within(p.codec)
        f = AffineFlow.load(out / "flow.npz")
        d = dict(np.load(out / "adjust.npz"))
        choice = p.choices["selected"]
        info = dict(p.train, y=d["y"])
        self.delta = choice["factor"] * predict(
            **info, query=idx, **{k: choice[k] for k in ["style", "kind", "ridge"]}
        )
        self.standard = f
        self.models = {
            "centered": f,
            "center075": adjust(f, f.mean, 0.75),
            "center050": adjust(f, f.mean, 0.5),
            "robust": adjust(f, d["location"], 1.0),
            "robust075": adjust(f, d["location"], 0.75),
            "robust050": adjust(f, d["location"], 0.5),
        }

    def __call__(self, i, seed, x):
        u = self.chart.convert(x)
        delta = self.delta[i]
        result = {k: m.predict(u, delta) for k, m in self.models.items()}
        for name, k in [("center", "centered"), ("robust", "robust")]:
            m = self.models[k]
            result[name + "_translation"] = m.predict(u, delta, "translation")
            result[name + "_mean"] = m.predict(u, delta, "mean")
        result["robust_blind"] = self.models["robust"].predict(u)
        return {k: self.chart.convert(z, True) for k, z in result.items()}


if __name__ == "__main__":
    train()
    start(arms=labels)
    env["extend"] = CenteredModel(env["predictor"], env["idx"])
    score_all(out, workers=14)
    a = np.load(trained / "evaluation.npz")
    data = np.load(out / "evaluation.npz")
    np.testing.assert_allclose(
        data["scores"][:, 0], a["scores"][:, list(a["arms"]).index("flow")], atol=1e-7
    )
    print("paired")
