"""Matched affine transport and train-only shape imputation for three control states."""

import json
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_118 import out as prev
from src.cli.pop_fm.h1 import load
from src.cli.pop_fm.h1 import out as prep
from src.nn.pop_fm.beta.histograms import Histograms
from src.nn.pop_fm.beta.histograms.comparators import Regression
from src.nn.scp_fm.alternate import Alternative, encode
from src.nn.scp_fm.tau import Tau

out = prev.parent / "exp_119"
kinds = ["full", "linear", "nonlinear"]
spec = {}


def control(i):
    ids = np.random.default_rng([9622, i]).choice(spec["ntc"], 128, replace=True)
    return encode(spec["c"][ids], spec["h"], spec["b"], spec["models"])


def train():
    out.mkdir(parents=True, exist_ok=True)
    tau = Tau.load(prev.parent / "exp_116/model")
    b = tau.model.codec
    a = np.load(prep / "train.npz")
    base = tau.model.baseline
    idx = a["idx"]
    observed = a["z"][np.arange(len(idx)), 0, idx]
    w = np.load(prev.parent / "exp_116/training.npz")["weights"]
    choice = json.loads((prev.parent / "exp_117/choice.json").read_text())
    assert choice["direct"] == "slope"
    beta = choice["fits"]["slope"]
    spec.update(
        ntc=np.load(prep / "controls.npz")["train"],
        c=load("train"),
        b=b,
        models={k: Regression.load(prev / f"{k}.npz") for k in kinds},
        h=Histograms.load(prev / "factors.npz"),
    )
    with get_context("fork").Pool(6) as pool:
        draws = pool.map(control, range(384))
    print("encoded controls")
    audit = {}
    for kind in kinds:
        model = spec["models"][kind]
        u = np.stack([x[kind] for x in draws])
        f, err = Alternative.fit(model, b, base, u, idx, observed, w, beta)
        f.save(out / f"{kind}.npz")
        s = Alternative.load(out / f"{kind}.npz")
        q = idx[:3]
        shifts = s.prepare(tau.model, q, model)
        np.testing.assert_array_equal(
            f.transport(u[0], sum(shifts)[0]), s.transport(u[0], sum(shifts)[0])
        )
        assert err < 1e-3 and abs(s.tail - 1) < 0.5
        audit[kind] = dict(width=len(s.center), tail=s.tail, relative_error=err)
        print(kind, audit[kind])
    (out / "fit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    train()
