"""Train three charts and verify closed-loop count generation from saved fields."""

import json
import time

import numpy as np

from src.cli.pop_fm.exp_127 import training
from src.cli.pop_fm.h1 import load
from src.cli.pop_fm.h1 import out as prep
from src.nn.pop_fm.beta.coordinates import probabilities
from src.nn.scp_fm.phi import Phi
from src.nn.scp_fm.upsilon import Upsilon

out = prep.parent / "exp_128"
families = ["root_fixed", "root_equal", "log_fixed"]


def samples(m):
    a, x = training(m)
    t = np.load(prep / "train.npz")
    h = np.load(prep.parent / "exp_116/training.npz")
    raw = t["z"][:, 0]
    idx = t["idx"]
    np.testing.assert_array_equal(idx, m.model.train["idx"])
    z = np.hstack([m.model.cross.take(m.model.codec.take(raw)), h["mean"]])
    return a, x, z, raw[np.arange(len(idx)), idx], h["weights"]


def check(m, path, sources, names):
    u = Phi.load(path)
    C, D = u.prepare(names)
    moment = []
    clocks = []
    spread = []
    for i, x in enumerate(sources):
        now = time.perf_counter()
        z = u.coordinates(u.encode(x))
        tc = time.perf_counter()
        ctx = (C[i], D[i])
        y = u.transport(z, ctx)
        tf = time.perf_counter()
        np.testing.assert_array_equal(y, m.transport(z, ctx))
        assert y.shape == (5860,) and y.dtype == np.float32
        t16 = u.path(z, ctx)
        t64 = u.path(z, ctx, steps=64)
        np.testing.assert_allclose(t16[0], z, atol=1e-7)
        np.testing.assert_allclose(t16[-1], y, atol=1e-7)
        v = u.from_coordinates(t16)
        j = u.chart.main
        eig = np.linalg.eigvalsh(u.chart.cross.matrix(v[:, :j]))
        p = probabilities(v[:, j:])
        assert p.min() >= 0 and np.min(eig) > 0
        w = y.astype(float) @ u.basis
        spread.append(
            [
                np.linalg.norm(z),
                np.linalg.norm(y - z),
                np.linalg.norm(y - w @ u.basis.T),
            ]
        )
        delta = np.linalg.norm(t16[-1] - t64[-1]) / np.linalg.norm(t64[-1])
        moment.append([delta, np.min(eig), np.max(abs(p.sum(-1) - 1))])
        if i < 4:
            start = time.perf_counter()
            counts = u.decode(y, seed=17 + i)
            clocks.append([tc - now, tf - tc, time.perf_counter() - start])
            assert (
                counts.min() >= 0
                and counts.sum(1).min() > 0
                and counts.shape == x.shape
            )
            ref = m.predict(x, names[i], seed=17 + i)
            np.testing.assert_array_equal(y, ref[-1])
            np.testing.assert_array_equal(counts, ref[0])
    return dict(
        size=sum(k.stat().st_size for k in path.glob("*.npz")),
        timing=np.median(clocks, 0).tolist(),
        norm_delta_tail=np.mean(spread, 0).tolist(),
        max_error=float(np.max(moment, 0)[0]),
        min_eig=float(np.min(moment, 0)[1]),
        mass_error=float(np.max(moment, 0)[2]),
    )


def main():
    out.mkdir(exist_ok=True, parents=True)
    t = Upsilon.load(prep.parent / "exp_124/5860")
    data = samples(t)
    ntc = np.load(prep / "controls.npz")["train"]
    sources = load("train")[
        np.random.default_rng(12801).choice(ntc, (20, 128), replace=True)
    ]
    names = list(np.load(prep / "train.npz")["names"][: len(sources)])
    saved = np.load(prep.parent / "exp_127/scales.npz")
    report = {}
    for key in families:
        kind, scale = key.split("_")
        now = time.perf_counter()
        m = Phi.fit(t, *data, root=kind == "root", scaling=scale)
        elapsed = time.perf_counter() - now
        np.testing.assert_allclose(m.scale, saved[key], atol=1e-12)
        m.save(out / key)
        c = check(m, out / key, sources, names)
        c["fit_seconds"] = elapsed
        report[key] = c
        print(key, c)
    (out / "models.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
