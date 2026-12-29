"""Every arm of the new predictor reads only a population endpoint at generation."""

import numpy as np
import torch

from src.cli.scp_fm.exp_101 import arms, conditions, seeds, tensor
from src.cli.scp_fm.exp_109 import PopulationModels
from src.cli.scp_fm.exp_109 import out as prior
from src.cli.scp_fm.exp_112 import model_path, out
from src.cli.scp_fm.score_100 import env, score_all, start
from src.nn.sc_fm.beta import Velocity
from src.nn.scp_fm.population import shrink
from src.nn.scp_fm.rho import CountFlow

labels = [
    "control",
    "thin",
    "flow",
    "mid_translation",
    "mid_flow",
    "rho_translation",
    "rho_translation_blind",
    "rho_flow",
    "rho_blind",
    "rho_pure",
    "rho_shuffle",
    "rho_mean",
    "rho_pooled",
    "rho_flow_no_shape",
] + ["rho_" + k for k in arms + ["one"]]


class Integrated:
    def __init__(self, names, idx, labels):
        torch.set_num_threads(1)
        self.labels = labels
        self.model = CountFlow.load(model_path)
        m = self.model.model
        self.pooled = shrink(m.flow, 0.5)
        self.c, self.d = m.prepare(names)
        rng = np.random.default_rng(11211)
        perm = rng.permutation(len(names))
        self.shuffle = np.empty_like(perm)
        self.shuffle[perm] = np.roll(perm, 1)
        assert (self.shuffle != np.arange(len(perm))).all()
        self.cond = conditions(m, idx)
        params = np.load(out / "scales.npz")
        self.scale = params["scale"]
        self.networks = {}
        self.modes = [k for k in arms + ["one"] if "rho_" + k in labels]
        self.previous = PopulationModels(names, labels)
        for k in set(["cal" if method == "one" else method for method in self.modes]):
            for seed in seeds:
                model = Velocity(
                    tensor(params["variance0"]), tensor(params["variance1"])
                )
                model.load_state_dict(
                    torch.load(
                        out / f"{k}_{seed}.pt", weights_only=True, map_location="cpu"
                    )
                )
                self.networks[k, seed] = model.eval()

    def decoder(self, i, seed, r):
        s = int(np.random.SeedSequence([11220, i, seed, r]).generate_state(1)[0])
        return self.model.readout.decoder(self.model.model.codec.basis, 128, s)

    @torch.no_grad()
    def __call__(self, i, seed, source):
        result = self.previous(i, seed, source)
        m = self.model.model
        b = m.codec
        f = m.flow
        x = b.encode(source)
        d = self.d[i]
        c = self.c[i]
        for key, shift, method, op in [
            ("rho_flow", d + c, "flow", f),
            ("rho_pooled", d + c, "flow", self.pooled),
            ("rho_translation", d + c, "translation", f),
            ("rho_translation_blind", d, "translation", f),
            ("rho_mean", d + c, "mean", f),
            ("rho_blind", d, "flow", f),
            ("rho_pure", c, "flow", f),
            ("rho_shuffle", d + self.c[self.shuffle[i]], "flow", f),
        ]:
            if key in self.labels:
                result[key] = b.lift(m.transport(x, shift, method, op))
        u = f.coordinates(m.chart.convert(x))
        h = u @ f.basis
        tail = f.tail * (u - h @ f.basis.T)
        start = tensor((h / self.scale)[None])
        for key in self.modes:
            net = self.networks["cal" if key == "one" else key, seed]
            y = net.integrate(start, self.cond[:, i : i + 1], key)[0].numpy()
            final = f.mean + d + tail + (y * self.scale) @ f.basis.T
            result["rho_" + key] = b.lift(m.chart.convert(f.raw(final), True))
        return result


def initialize(role="validation", choice=labels):
    start(role=role, arms=choice)
    op = Integrated(env["names"], env["idx"], choice)
    env["populations"] = op
    env["anonymous"] = op.decoder


if __name__ == "__main__":
    initialize()
    score_all(out, workers=16)
    with np.load(prior / "evaluation.npz") as a, np.load(out / "evaluation.npz") as b:
        for k in set(a["arms"]) & set(labels):
            np.testing.assert_allclose(
                a["values"][..., list(a["arms"]).index(k), :],
                b["values"][..., labels.index(k), :],
                atol=1e-7,
            )
    print("matched controls")
