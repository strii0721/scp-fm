"""Check validity of covariance along paired population paths and delivered counts."""

import numpy as np

from src.cli.pop_fm.score_096 import seeds, state
from src.cli.scp_fm.exp_100 import prep
from src.cli.scp_fm.exp_112 import model_path
from src.cli.scp_fm.exp_112 import out as prev
from src.cli.scp_fm.score_100 import env, score_all, start
from src.cli.scp_fm.score_112 import Integrated
from src.nn.scp_fm.log_chart import LogChart, LogPopulationFlow, aligned_lift, unpack
from src.nn.scp_fm.population import Chart, PopulationFlow, fit_operator, shrink

out = prev.parent / "exp_113"
labels = [
    "control",
    "flow",
    "rho_translation",
    "rho_flow",
    "rho_pooled",
    "rho_aligned",
    "rho_log",
    "rho_log_pool",
    "rho_log_translation",
    "rho_log_blind",
    "rho_log_translation_blind",
    "rho_log_mean",
    "rho_log_no_shape",
    "rho_log_unaligned",
]


def train():
    out.mkdir(parents=True, exist_ok=True)
    p = PopulationFlow.load(model_path)
    a = np.load(prep / "train.npz")
    c = np.load(prep / "base.npz")
    f, y, w = fit_operator(
        p.codec, a["z"], c["base"], c["z"], a["idx"], chart_type=LogChart
    )
    m = LogPopulationFlow(p.codec, f, p.genes, p.baseline, dict(p.train, y=y))
    m.save(out / "log")
    print("fit", f.tail, 1 / (w @ w))


def trajectory(c0, c1, steps=16):
    def speed(t):
        return np.linalg.solve((1 - t) ** 2 * c0 + t**2 * c1, t * c1 - (1 - t) * c0)

    x = np.eye(len(c0))
    path = [x]
    for i in range(steps):
        mid = x + x @ speed(i / steps) / (2 * steps)
        x = x + mid @ speed((i + 0.5) / steps) / steps
        path.append(x)
    return np.stack(path)


def path_check(models, names):
    samples = []
    ids = []
    for i in range(len(names)):
        for seed in seeds:
            for r in range(2):
                g = np.random.default_rng([10013, i, seed, r])
                a = state["c"][g.choice(state["ntc"]["validation"], 128, replace=True)]
                samples.append(models[0].codec.encode(a))
                ids.append(i)
    x = np.stack(samples)
    all_paths = []
    for m in models:
        f = m.flow
        chart = m.chart
        u = chart.convert(x)
        np.testing.assert_allclose(chart.convert(u, True), x, atol=2e-7)
        base = f.coordinates(u)
        h = base @ f.basis
        drift = f.mean + sum(m.prepare(names))[ids]
        r = base - h @ f.basis.T
        coupled = trajectory(f.c0, f.c1)
        tail = trajectory(np.array([[f.v0]]), np.array([[f.v1]]))[:, 0, 0]
        np.testing.assert_allclose(coupled[-1], f.coupling, atol=1e-9)
        T = []
        for a, M, v in zip(np.linspace(0, 1, 17), coupled, tail, strict=True):
            value = f.raw(a * drift + (h @ M) @ f.basis.T + v * r)
            z = chart.convert(value, True)
            if a == 1:
                np.testing.assert_allclose(z, m.transport(x, drift - f.mean), atol=1e-7)
            simple = Chart(m.codec).convert(z)
            C = unpack(simple, chart.depth_index, 49, chart.ld)
            eig = np.linalg.eigvalsh(C)
            T.append(
                np.stack(
                    (
                        eig[:, 0],
                        (eig < -1e-7).sum(1),
                        np.maximum(-eig, 0).sum(1) / abs(eig).sum(1),
                    ),
                    axis=-1,
                )
            )
        all_paths.append(T)
        print(
            "path",
            np.min(np.array(T)[..., 0]),
            np.mean(np.array(T)[-1, :, 1:3], axis=0),
        )
    np.savez(out / "paths.npz", trajectory=all_paths, indices=ids, names=names)


class LogModels(Integrated):
    def __init__(self, names, idx, labels):
        super().__init__(names, idx, labels)
        self.log_model = LogPopulationFlow.load(out / "log")
        self.lc, self.ld = self.log_model.prepare(names)
        self.reduced = shrink(self.log_model.flow, 0.5)

    def __call__(self, i, seed, source):
        result = super().__call__(i, seed, source)
        m = self.model.model
        x = m.codec.encode(source)
        if "rho_aligned" in self.labels:
            y = m.transport(x, self.c[i] + self.d[i])
            result["rho_aligned"] = aligned_lift(m.codec, y)
        net = self.log_model
        c, d = self.lc[i], self.ld[i]
        for name, method, op, shift in [
            ("rho_log", "flow", net.flow, c + d),
            ("rho_log_pool", "flow", self.reduced, c + d),
            ("rho_log_translation", "translation", net.flow, c + d),
            ("rho_log_blind", "flow", net.flow, d),
            ("rho_log_translation_blind", "translation", net.flow, d),
            ("rho_log_mean", "mean", net.flow, c + d),
        ]:
            if name in self.labels:
                y = net.transport(x, shift, method, op)
                result[name] = aligned_lift(net.codec, y)
                if name == "rho_log" and "rho_log_unaligned" in self.labels:
                    result["rho_log_unaligned"] = net.codec.lift(y)
        return result


def main():
    train()
    start(arms=labels)
    model = LogModels(env["names"], env["idx"], labels)
    env["populations"] = model
    env["anonymous"] = model.decoder
    path_check([model.model.model, model.log_model], env["names"])
    score_all(out, workers=15)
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
