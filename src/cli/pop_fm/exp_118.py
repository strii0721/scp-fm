"""Cross-validated imputation of unobserved shape using only training conditions."""

import json
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.h1 import groups, load
from src.cli.pop_fm.h1 import out as prep
from src.nn.pop_fm.beta.histograms import Histograms, features, histogram
from src.nn.pop_fm.beta.histograms.comparators import (
    assemble,
    fit,
    rff,
    rff_parameters,
)
from src.nn.scp_fm.log_chart import unpack
from src.nn.scp_fm.tau import Tau, logratio

out = prep.parent / "exp_118"
spec = {}


def training_features(i):
    ids = spec["targets"][i]
    h = spec["factors"]
    W = spec["W"]
    rows = []
    for ix in np.array_split(ids, 1 + len(ids) // 256):
        v = (features(spec["data"][ix], h.axes) - h.center) @ h.operator
        rows.append(v)
    f = np.vstack(rows)
    v = rff(f, W)
    rng = np.random.default_rng([9621, i, 1])
    subsets = [np.arange(len(f))] + [
        rng.choice(len(f), 128, replace=True) for _ in range(8)
    ]
    return np.stack([v[ix].mean(0, dtype=float) for ix in subsets]), np.stack(
        [histogram(f[ix, :8], h.grid) for ix in subsets]
    )


def main():
    out.mkdir(exist_ok=True)
    tau = Tau.load(out.parent / "exp_116/model")
    b = tau.model.codec
    data = load("train")
    ntc = np.load(prep / "controls.npz")["train"]
    ids = np.random.default_rng(11000).choice(ntc, 8192, replace=False)
    h = Histograms.fit(data[ids], b.basis, tau.readout, d=50)
    h.save(out / "factors.npz")
    a = np.load(prep / "train.npz")
    targets = groups("train")
    assert list(targets) == list(a["names"])
    spec.update(
        targets=list(targets.values()), W=rff_parameters(), data=data, factors=h
    )
    with get_context("fork").Pool(6) as pool:
        r = []
        for i, z in enumerate(pool.imap(training_features, range(len(targets)))):
            r.append(z)
            if i % 25 == 24:
                print("encoded", i + 1)
    harmonic, hist = [np.stack(x) for x in zip(*r, strict=True)]
    np.testing.assert_allclose(
        hist[:, 1:], np.load(out.parent / "exp_116/training.npz")["targets"], atol=3e-5
    )
    raw = a["z"].reshape(-1, b.basis.size)
    pc = b.take(raw)
    u = tau.model.chart.convert(pc)
    C = unpack(u, b.depth_index, 49, b.basis.log_depth)
    i, j = np.triu_indices(49)
    y = np.column_stack(
        (u[:, b.depth_index], C[:, i, j], logratio(hist.reshape(len(raw), -1)))
    )
    ids = np.repeat(np.arange(len(targets)), 9)
    from src.nn.pop_fm.beta.histograms.comparators import extra_genes

    extra = extra_genes(b, tau.model.baseline)
    report = {}
    for kind in ["full", "linear", "nonlinear"]:
        x = assemble(
            b, raw[:, : len(b.avg)], pc, harmonic.reshape(len(raw), -1), kind, extra
        )
        model, report[kind] = fit(x, y, ids, kind, b, extra)
        model.save(out / f"{kind}.npz")
        print(kind, x.shape, report[kind]["ridge"])
    (out / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
