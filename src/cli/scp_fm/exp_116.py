"""Estimate conditional signals and affine velocities for eight shape histograms."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.h1 import groups, load
from src.cli.pop_fm.h1 import out as prep
from src.nn.pop_fm.beta.copula.hurdle import Hurdle
from src.nn.pop_fm.beta.histograms import Histograms, features, histogram
from src.nn.sc_fm.nu_covariance import robust_weights
from src.nn.scp_fm.log_chart import LogPopulationFlow
from src.nn.scp_fm.tau import ShapeFlow, Tau, logratio, softmax

out = prep.parent / "exp_116"
spec = {}


def compute(ix):
    h = spec["hist"]
    return (features(spec["counts"][ix], h.axes) - h.center) @ h.operator


def train():
    out.mkdir(exist_ok=True)
    p = LogPopulationFlow.load(out.parent / "exp_113/log")
    h = Histograms.load(out.parent / "exp_115/hist.npz")
    noise = Hurdle.load(out.parent / "exp_111/hurdle.npz")
    a = np.load(prep / "train.npz")
    ntc = np.load(prep / "controls.npz")["train"]
    names = groups("train")
    assert list(names) == list(a["names"])
    spec["hist"] = h
    spec["counts"] = load("train")
    # Explicitly enumerate only the training role. Some NTC rows in this file are reserved.
    ids = np.concatenate([ntc] + list(names.values()))
    assert len(np.unique(ids)) == len(ids)
    features_by_row = np.full((len(spec["counts"]), len(h.center)), np.nan)
    with get_context("fork").Pool(int(os.getenv("WORKERS", "6"))) as pool:
        specs = np.array_split(ids, 1 + len(ids) // 384)
        for ix, z in zip(specs, pool.imap(compute, specs), strict=True):
            features_by_row[ix] = z

    def observe(ids):
        z = features_by_row[ids]
        assert np.isfinite(z).all()
        return histogram(z, h.grid)

    draw = []
    mean = []
    for i, idx in enumerate(names.values()):
        rng = np.random.default_rng([9621, i, 1])
        draw.append([observe(rng.choice(idx, 128, replace=True)) for _ in range(8)])
        mean.append(observe(idx))
    draw = np.stack(draw)
    control = np.stack(
        [
            observe(np.random.default_rng([9622, i]).choice(ntc, 128, replace=True))
            for i in range(384)
        ]
    )
    t = p.codec.take(a["z"][:, 0])
    q = t[:, p.codec.n_mean : p.codec.depth_index]
    shifted = (
        q
        + (p.baseline[a["idx"]] - a["z"][np.arange(len(q)), 0, a["idx"]])[:, None]
        * p.codec.basis.axes[a["idx"]]
    )
    w = robust_weights(shifted)
    f = ShapeFlow.fit(control, draw, w)
    m = Tau(p, noise, h, f)
    m.save(out / "model")
    np.savez(out / "training.npz", targets=draw, mean=mean, controls=control, weights=w)
    model = Tau.load(out / "model")
    co = tuple(v[0] for v in m.prepare([a["names"][0]]))
    case = spec["counts"][ntc[:128]]
    u = m.encode(case)
    v = m.transport(u, co)
    y = m.decode(v)
    new, u1, v1 = model.predict(case, a["names"][0])
    np.testing.assert_array_equal(y, new)
    np.testing.assert_allclose(v, v1, atol=1e-10)
    np.testing.assert_allclose(u, u1, atol=1e-10)
    restored = softmax(logratio(draw))
    bias = np.mean(np.sum(abs(restored - draw), axis=-1) / 8)
    diff = f.operator.swapaxes(-1, -2) @ f.c0 @ f.operator - f.c1
    report = dict(
        width=m.width,
        average_l1_observed=float(bias),
        max_abs=float(np.max(abs(restored - draw))),
        covariance_error=float(np.linalg.norm(diff) / np.linalg.norm(f.c1)),
        stored_bytes=sum(x.stat().st_size for x in (out / "model").glob("*.npz")),
    )
    print("verified", report)
    (out / "model.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()
