"""Move the estimated direct effect inside the flow and ban label input to decoding."""

import json

import numpy as np

from src.cli.scp_fm.exp_100 import out as trained
from src.cli.scp_fm.exp_100 import prep
from src.cli.scp_fm.exp_106 import Comparison
from src.cli.scp_fm.exp_106 import out as prev
from src.cli.scp_fm.score_100 import env, score_all, start
from src.nn.pop_fm.beta.projection import BlockCodec
from src.nn.scp_fm.nu import Predictor
from src.nn.scp_fm.population import PopulationFlow, fit_operator, shrink

out = prev.parent / "exp_109"
obs = prev.parent / "exp_108"


def candidates():
    linear = json.loads((obs / "linear/summary.json").read_text())
    eligible = [name for name, v in linear.items() if v["accepted"]]
    key = min(eligible, key=lambda name: linear[name]["width"])
    return {
        "small": "h2048_r16",
        "mid": "h3072_r16",
        "fixed": "linear/" + key,
        "nu": None,
    }


def train():
    out.mkdir(parents=True, exist_ok=True)
    models = candidates()
    p = Predictor.load(trained)
    a = np.load(prep / "train.npz")
    c = np.load(prep / "base.npz")
    full = a["z"]
    idx = a["idx"]
    controls = c["z"]
    manifest = {}
    for name, label in models.items():
        b = BlockCodec.load(obs / (label + ".npz"), p.codec) if label else p.codec
        f, y, weights = fit_operator(b, full, c["base"], controls, idx)
        net = PopulationFlow(b, f, p.genes, p.baseline, dict(p.train, y=y))
        net.save(out / name)
        restored = PopulationFlow.load(out / name)
        mini = b.take(controls[:3])
        u, v = net.prepare(list(a["names"][:3]))
        ans = net.transport(mini, u + v)
        np.testing.assert_allclose(
            ans,
            restored.transport(mini, sum(restored.prepare(list(a["names"][:3])))),
            atol=1e-8,
        )
        np.testing.assert_allclose(
            net.chart.convert(net.chart.convert(mini), True), mini, atol=1e-7
        )
        err = np.linalg.norm(f.coupling.T @ f.c0 @ f.coupling - f.c1) / np.linalg.norm(
            f.c1
        )
        manifest[name] = dict(
            label=label,
            width=b.width,
            tail=f.tail,
            covariance_error=float(err),
            direct=f.direct,
            ess=float(1 / (weights @ weights)),
        )
        print("fit", name, manifest[name])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


class PopulationModels:
    def __init__(self, names, labels):
        self.entries = {}
        self.labels = labels
        for name in candidates():
            if not any(k.startswith(name + "_") for k in labels):
                continue
            net = PopulationFlow.load(out / name)
            c, d = net.prepare(names)
            self.entries[name] = (net, c, d, shrink(net.flow, 0.5))

    def __call__(self, i, seed, source):
        outputs = {}
        for prefix, (m, c, d, shared) in self.entries.items():
            x = m.codec.encode(source)
            for label, shift, method, operator in [
                ("flow", c[i] + d[i], "flow", m.flow),
                ("translation", c[i] + d[i], "translation", m.flow),
                ("mean", c[i] + d[i], "mean", m.flow),
                ("blind", d[i], "flow", m.flow),
                ("pure", c[i], "flow", m.flow),
                ("pooled", c[i] + d[i], "flow", shared),
            ]:
                key = prefix + "_" + label
                if key not in self.labels:
                    continue
                endpoint = m.transport(x, shift, method, operator)
                outputs[key] = m.codec.lift(endpoint)
        return outputs


def main():
    train()
    labels = ["control", "flow", "robust_translation", "robust"]
    for k in candidates():
        labels += [k + "_translation", k + "_flow"]
    labels += ["mid_mean", "mid_blind", "mid_pure", "mid_pooled", "mid_flow_no_shape"]
    start(arms=labels)
    env["extend"] = Comparison(env["predictor"], env["idx"])
    env["populations"] = PopulationModels(env["names"], labels)
    score_all(out, workers=16)
    with np.load(prev / "evaluation.npz") as a, np.load(out / "evaluation.npz") as b:
        for label in set(labels) & set(a["arms"]):
            np.testing.assert_allclose(
                a["values"][..., list(a["arms"]).index(label), :],
                b["values"][..., labels.index(label), :],
                atol=1e-7,
            )
    print("replicated previous scores")


if __name__ == "__main__":
    main()
