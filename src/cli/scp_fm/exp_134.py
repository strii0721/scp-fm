"""Build complete local conditional velocities and verify trajectories and counts."""

import json
import os
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_133 import options
from src.cli.pop_fm.h1 import groups, load
from src.cli.pop_fm.h1 import out as prep
from src.cli.scp_fm.exp_128 import samples
from src.nn.pop_fm.beta.local.mixed import DepthLocal
from src.nn.pop_fm.beta.coordinates import probabilities
from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.phi import Phi

out = prep.parent / "exp_134"
cache = {}


def block(ix):
    return cache["s"].project(cache["data"][ix], cache["basis"])


def training(codec, s, workers):
    c = load("train")
    ntc = np.load(prep / "controls.npz")["train"]
    names = groups("train")
    tr = np.load(prep / "train.npz")
    assert list(names) == list(tr["names"])
    cache.update(s=s, data=c, basis=codec.model.codec.basis)
    ids = np.concatenate([ntc, *names.values()])
    assert len(ids) == len(np.unique(ids))
    a = np.full((len(c), 8), np.nan)
    with get_context("fork").Pool(workers) as pool:
        parts = np.array_split(ids, 1 + len(ids) // 384)
        for j, v in zip(parts, pool.imap(block, parts), strict=True):
            a[j] = v

    def vector(j):
        return s.vector(a[j], "mixed").astype("f")

    controls, x, z, t, w = samples(codec)
    for i, j in enumerate(names.values()):
        rng = np.random.default_rng([9621, i, 1])
        x[i, :, -256:] = np.stack(
            [vector(rng.choice(j, 128, replace=True)) for _ in range(8)]
        )
        z[i, -256:] = vector(j)
    for i in range(len(controls)):
        j = np.random.default_rng([9622, i]).choice(ntc, 128, replace=True)
        controls[i, -256:] = vector(j)
    np.savez(
        out / "local_stats.npz",
        controls=controls[:, -256:],
        targets=x[..., -256:],
        whole=z[:, -256:],
    )
    return controls, x, z, t, w


def audit(model, root, controls):
    m = LocalFlow.load(root)
    t = np.load(prep / "train.npz")
    targets = list(t["names"][:24])
    ntc = np.load(prep / "controls.npz")["train"]
    c, d = m.prepare(targets)
    check = []
    counts = load("train")
    vtime = []
    for i, name in enumerate(targets):
        ids = np.random.default_rng([9622, i]).choice(ntc, 128, replace=True)
        x = counts[ids]
        ctx = (c[i], d[i])
        tic = time.perf_counter()
        z = m.encode(x)
        u = m.coordinates(z)
        toc = time.perf_counter()
        y = m.transport(u, ctx)
        tm = time.perf_counter()
        np.testing.assert_array_equal(y, model.transport(u, ctx))
        path = m.path(u, ctx)
        np.testing.assert_allclose(y, path[-1], atol=1e-7)
        ref = m.path(u, ctx, steps=64)
        er = np.linalg.norm(y - ref[-1]) / np.linalg.norm(ref[-1])
        v = m.from_coordinates(path)
        prob = probabilities(v[:, m.chart.main : m.chart.main + 32])
        assert prob.min() >= 0
        eig = np.linalg.eigvalsh(m.chart.cross.matrix(v[:, : m.chart.main]))
        full, buf = m.lift(y)
        _, free = m.lift(y, fix=False)
        r = buf[32:].reshape(16, 14)
        assert r[:, 0].min() >= 0 and np.isclose(r[:, 0].sum(), 1)
        neg = (free[32::14] < 0).sum()
        err = np.linalg.norm(buf - free)
        diff = [
            np.max(abs(z - p))
            for p in [controls[i], v[0], m.encode(x[::-1]), m.encode(np.vstack([x, x]))]
        ]
        assert max(diff) < 1.0e-4 and eig.min() > 0
        check.append([*diff, er, eig.min(), neg, err])
        if i < 4:
            start = time.perf_counter()
            raw = m.decode(y, 17 + i)
            speed = time.perf_counter() - start
            vtime.append([toc - tic, tm - toc, speed])
            out, z0, z1 = model.predict(x, name, seed=17 + i)
            np.testing.assert_array_equal(y, z1)
            np.testing.assert_array_equal(raw, out)
            np.testing.assert_array_equal(u, z0)
    q = np.array(check)
    np.save(root.parent / (root.name + "_paths.npy"), q)
    return dict(
        width=m.width,
        bytes=sum(x.stat().st_size for x in root.glob("*.npz")),
        diff=q[:, :4].max(0).tolist(),
        error=q[:, 4].max(),
        eig=q[:, 5].min(),
        negative=q[:, 6].mean(),
        repair_norm=q[:, 7].mean(),
        seconds=np.median(vtime, 0).tolist(),
    )


def main():
    out.mkdir(exist_ok=True, parents=True)
    m = Phi.load(prep.parent / "exp_128/root_fixed")
    s = DepthLocal.load(prep.parent / "exp_131/shape.npz")
    data = training(m.codec, s, int(os.getenv("WORKERS", "6")))
    print("features ready")
    choice = json.loads((prep.parent / "exp_133/choice.json").read_text())["selection"]
    print("choice", choice)
    report = {}
    for key in ["residual", "direct"]:
        now = time.perf_counter()
        f = LocalFlow.fit(
            m.codec, s, data, options[choice or "middle"], key == "residual"
        )
        elapsed = time.perf_counter() - now
        root = out / key
        f.save(root)
        report[key] = audit(f, root, data[0])
        report[key]["fitted_seconds"] = elapsed
        print(key, report[key])
    (out / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
