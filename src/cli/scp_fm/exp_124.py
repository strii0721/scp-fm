"""Fit, serialize and numerically verify the compact population velocities."""

import json
import time

import numpy as np

from src.cli.pop_fm.h1 import load
from src.cli.pop_fm.h1 import out as prep
from src.nn.pop_fm.beta.sparse.adaptive import Adaptive
from src.nn.pop_fm.beta.sparse.covariance import Cross
from src.nn.scp_fm.tau import Tau
from src.nn.scp_fm.upsilon import Upsilon

out = prep.parent / "exp_124"
widths = [3940, 4708, 5476, 5860]


def checks(model, sources, targets, path):
    u = Upsilon.load(path)
    b = u.model.codec
    cc = u.model.cross
    ctx = u.prepare(targets)
    records = []
    for i, x in enumerate(sources):
        now = time.perf_counter()
        z = u.encode(x)
        elapsed = time.perf_counter() - now
        c = tuple(v[i] for v in ctx)
        np.testing.assert_array_equal(z, model.encode(x))
        assert len(z) == model.width and z.dtype == np.float32
        a = u.encode(x[::-1])
        v = u.encode(np.vstack([x, x]))
        s = (
            u.encode(x[:51]).astype(float) * 51 + u.encode(x[51:]).astype(float) * 77
        ) / 128
        add = np.array([abs(z - k).max() for k in (a, v, s)])
        np.testing.assert_array_less(add, 5e-5)
        z0 = u.coordinates(z)
        reference = u.path(z, c, 64)
        steps = u.path(z, c, 16)
        np.testing.assert_allclose(steps[0], z0, atol=1e-8)
        start = time.perf_counter()
        y = u.transport(z, c)
        velocity = time.perf_counter() - start
        np.testing.assert_array_equal(y, model.transport(z, c))
        solved = u.from_coordinates(steps[-1])
        np.testing.assert_allclose(y, solved, atol=1e-6)
        rel = np.linalg.norm(steps[-1] - reference[-1]) / np.linalg.norm(reference[-1])
        endpoint = np.stack([u.from_coordinates(row) for row in steps])
        k = u.model.chart.width
        eig = np.linalg.eigvalsh(cc.matrix(endpoint[:, :k]))
        q = endpoint[:, k:].reshape(len(steps), 8, 32)
        assert (
            np.isfinite(eig).all()
            and np.min(eig) > 0
            and q.min() >= 0
            and q.sum(-1).max() < 1 + 1e-6
        )
        _, S = b.basis.moments(u.lift(y)[0])
        assert np.linalg.eigvalsh(S).min() > 0
        decode = None
        if i < 3:
            start = time.perf_counter()
            counts = u.decode(y, seed=17 + i)
            decode = time.perf_counter() - start
            check = model.predict(x, targets[i], seed=17 + i)[0]
            np.testing.assert_array_equal(counts, check)
            assert (
                counts.shape == x.shape
                and counts.min() >= 0
                and counts.sum(1).min() > 0
            )
        records.append(
            [
                *add,
                rel,
                eig.min(),
                q.min(),
                q.sum(-1).max(),
                elapsed,
                velocity,
                decode if decode else 0.0,
            ]
        )
    r = np.array(records)
    result = dict(
        width=u.width,
        bytes=sum(f.stat().st_size for f in path.glob("*") if f.is_file()),
        max_diff=r[:, :3].max(0).tolist(),
        max_rel_integration=float(r[:, 3].max()),
        min_eig=float(r[:, 4].min()),
        min_probability=float(r[:, 5].min()),
        max_partial_mass=float(r[:, 6].max()),
        encode=float(np.median(r[:, 7])),
        transport=float(np.median(r[:, 8])),
        decode=float(np.median(r[:3, 9])),
    )
    return result, r


def main():
    out.mkdir(exist_ok=True, parents=True)
    t = Tau.load(prep.parent / "exp_116/model")
    c = Cross.load(prep.parent / "exp_122/ordered12.npz")
    a = np.load(prep / "train.npz")
    d = np.load(prep / "base.npz")
    z = a["z"]
    controls = d["z"]
    beta = json.loads((prep.parent / "exp_117/choice.json").read_text())["fits"][
        "slope"
    ]
    choices = json.loads((prep.parent / "exp_123/choice.json").read_text())
    ntc = np.load(prep / "controls.npz")["train"]
    sources = load("train")[
        np.random.default_rng(12401).choice(ntc, (20, 128), replace=True)
    ]
    targets = list(a["names"][: len(sources)])
    audit = {}
    for item in choices.values():
        width = item["width"]
        nc = prep.parent / "exp_123" / (item["key"] + ".npz")
        b = Adaptive.load(nc, t.model.codec.ref)
        start = time.perf_counter()
        m = Upsilon.fit(t, b, c, z, d["base"], controls, a["idx"], beta)
        fitted = time.perf_counter() - start
        assert m.width == width
        path = out / str(width)
        m.save(path)
        report, stat = checks(m, sources, targets, path)
        report["fit_seconds"] = fitted
        audit[str(width)] = report
        np.save(out / f"audit_{width}.npy", stat)
        print(width, report)
    (out / "models.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
