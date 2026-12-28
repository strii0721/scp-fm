from src.cli.scp_fm.exp_100 import out as env_path

"""Use shared initial conditions and the same analytic complement in every neural arm."""

import numpy as np
import torch

from src.cli.scp_fm.exp_101 import arms, conditions, out, seeds, tensor
from src.cli.scp_fm.score_100 import env, score_all, start
from src.nn.sc_fm.beta import Velocity


class Neural:
    def __init__(self, predictor, idx, methods=None):
        torch.set_num_threads(1)
        self.p = predictor
        self.cond = conditions(predictor, idx)
        scal = np.load(out / "scales.npz")
        self.scale = scal["scale"]
        self.mu = scal["mu"]
        self.models = {}
        self.methods = methods or arms + ["one"]
        for seed in seeds:
            for k in set(["cal" if m == "one" else m for m in self.methods]):
                f = Velocity(tensor(scal["variance0"]), tensor(scal["variance1"]))
                f.load_state_dict(
                    torch.load(
                        out / f"{k}_{seed}.pt", weights_only=True, map_location="cpu"
                    )
                )
                self.models[k, seed] = f.eval()

    @torch.no_grad()
    def __call__(self, i, seed, x):
        f = self.p.flow
        u = f.coordinates(x)
        h = u @ f.basis
        r = f.tail * (u - h @ f.basis.T)
        z = tensor((h / self.scale)[None])
        ans = {}
        for k in self.methods:
            model = self.models["cal" if k == "one" else k, seed]
            v = model.integrate(z, self.cond[:, i : i + 1], k)[0].numpy()
            final = v * self.scale + self.mu
            ans[k] = f.raw(final @ f.basis.T + r)
        return ans


if __name__ == "__main__":
    start(arms=["flow"] + arms + ["one"])
    env["extend"] = Neural(env["predictor"], env["idx"])
    score_all(out)
    a = np.load(env_path / "evaluation.npz")
    b = np.load(out / "evaluation.npz")
    idx = list(a["arms"]).index("flow")
    np.testing.assert_array_equal(a["names"], b["names"])
    np.testing.assert_allclose(
        a["values"][:, :, :, idx], b["values"][:, :, :, 0], atol=1e-7
    )
    print("paired flow replicated")
