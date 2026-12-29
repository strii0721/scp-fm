"""Frozen H1 encoder and fitted conditional operators. No official test read here."""

import json

import numpy as np

from src.cli.pop_fm.h1 import g
from src.cli.pop_fm.h1 import out as prep
from src.nn.pop_fm.beta.cross_moments import Basis
from src.nn.pop_fm.beta.imputation import Readout
from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.sc_fm.nu_condition import predict
from src.nn.sc_fm.nu_flow import AffineFlow

out = prep.parent / "exp_100"


def codec_fit():
    d = dict(np.load(prep.parent / "exp_098/axes.npz"))
    a = np.load(prep / "axes.npz")
    b = Basis(a["center"], a["axes"], float(a["log_depth"]))
    spec = json.loads((prep.parent / "exp_099/summary.json").read_text())
    assert spec["accepted"][:2] == [False, True]
    d["indices"] = d["indices"][:12288]
    m = Readout.load(prep.parent / "exp_097/readout_1.npz")
    return PopulationCodec(b, m, **d)


def train():
    out.mkdir(exist_ok=True)
    c = codec_fit()
    assert c.width == 13562
    c.save(out / "codec.npz")
    a, v, base, feat = [
        dict(np.load(prep / f"{r}.npz"))
        for r in ["train", "validation", "base", "features"]
    ]
    f, y = AffineFlow.fit(c, a["z"], base["base"], base["z"], a["idx"])
    f.save(out / "flow.npz")
    prof = a["z"][:, 0, :g] - base["base"][:g]
    data = dict(control=feat["normalized"], profiles=prof, idx=a["idx"], y=y)
    np.savez(
        out / "training.npz", **data, genes=feat["genes"], baseline=base["base"][:g]
    )
    truth = f.coordinates(c.take(v["z"][:, 0])) - f.mean
    k = len(c.indices)
    j = c.depth_index
    loss = [slice(0, k), slice(k, j), slice(j + 2, None)]
    power = []
    index = np.full(g, -1)
    index[c.indices] = np.arange(k)
    ok = np.flatnonzero(index[v["idx"]] >= 0)
    for block in loss:
        t = truth[:, block].copy()
        m = np.ones_like(t)
        if block.start == 0:
            m[ok, index[v["idx"][ok]]] = 0
        power.append((t, m, np.sum(t * t * m)))
    trials = []
    for style in ["control", "profile", "both"]:
        for kind in ["linear", "poly", "rbf"]:
            for ridge in [0.3, 1.0, 3.0, 10.0]:
                pred = predict(
                    **data, query=v["idx"], style=style, kind=kind, ridge=ridge
                )
                est = pred @ f.basis.T
                for factor in [0.0, 0.25, 0.5, 1.0]:
                    scores = [
                        float(np.sum(((factor * est[:, sl] - t) ** 2) * m) / s)
                        for sl, (t, m, s) in zip(loss, power, strict=True)
                    ]
                    trials.append(
                        dict(
                            score=float(np.mean(scores)),
                            style=style,
                            kind=kind,
                            ridge=ridge,
                            factor=factor,
                            ratios=scores,
                        )
                    )
    trials = sorted(trials, key=lambda x: x["score"])
    best = {
        typ: next(d for d in trials if d["style"] == typ)
        for typ in ["control", "profile", "both"]
    }
    best["selected"] = trials[0]
    err = float(
        np.linalg.norm(f.coupling.T @ f.c0 @ f.coupling - f.c1) / np.linalg.norm(f.c1)
    )
    record = dict(
        best=best,
        grid=trials,
        width=c.width,
        dynamic=f.basis.shape[1],
        tail=f.tail,
        cov_error=err,
        direct=f.direct,
    )
    print("selected", best, "tail", f.tail, "cov error", err)
    (out / "selection.json").write_text(json.dumps(record, indent=2))
    (out / "choice.json").write_text(json.dumps(best, indent=2))
    print("ready")


if __name__ == "__main__":
    train()
