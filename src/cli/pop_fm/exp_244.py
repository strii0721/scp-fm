"""Construct conditional cell-level training examples from the raw count training split."""

import json
import time

import numpy as np

from src.cli.scp_fm.exp_211 import out as groups
from src.cli.scp_fm.exp_211 import partition, root
from src.cli.scp_fm.exp_233 import load, screens, train_seeds
from src.nn.pop_fm.beta.compact.cell_scores import FactorMap, condition, values
from src.nn.scp_fm.bootstrap_bank import coordinates

out = root.parent / "exp_244"


def table(m, x):
    return np.concatenate(
        [values(m.codec.basis, x[i : i + 256]) for i in range(0, len(x), 256)]
    )


def run(panel):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    if (d / "summary.json").is_file():
        return
    t = time.perf_counter()
    seed = train_seeds[0]
    m = load("m2816", seed, panel)
    bg, x, idx, sizes, genes = partition(panel, "train", True)
    np.testing.assert_array_equal(genes, m.genes)
    np.testing.assert_array_equal(idx, m.field.codec.model.train["idx"])
    tr = np.load(root / panel / "training.npz")
    control = table(m, bg)
    a = control[tr["factor_rows"]]
    factors = m.field.codec.readout.factors
    op = FactorMap.fit(a, factors)
    err = abs(op.transform(a) - factors).max()
    print(panel, "factors", err, flush=True)
    assert err < 0.003
    np.testing.assert_allclose(op.inverse(op.transform(a)), a, atol=1e-8)
    cells = np.vstack([control, table(m, x)]).astype("f")
    f = np.load(groups / panel / "train.npz")
    np.testing.assert_array_equal(f["idx"], idx)
    np.testing.assert_array_equal(f["sizes"], sizes)
    rows = np.vstack([f["src"], f["ref"].reshape(-1, 128) + len(bg)])
    index = np.repeat(np.arange(len(idx)), f["ref"].shape[1])
    labels = np.r_[np.full(len(f["src"]), -1), index]
    folds = np.random.default_rng(24400).permutation(len(idx)) % 5
    tune = np.r_[np.arange(len(f["src"])) % 10 == 0, folds[index] == 0]
    assert len(set(labels[tune]) & set(labels[~tune])) == 1
    print(panel, len(rows), np.sum(tune), flush=True)
    latent = np.vstack(
        [coordinates(m, f[k]).reshape(-1, m.width) for k in ("source", "target")]
    )
    for i in np.linspace(0, len(rows) - 1, 8, dtype=int):
        ids = rows[i] if labels[i] < 0 else rows[i] - len(bg)
        raw = bg[ids] if labels[i] < 0 else x[ids]
        z = m.coordinates(m.encode(raw))
        np.testing.assert_allclose(z, latent[i], atol=2e-4)

    def batch(i):
        sl = slice(i, i + 128)
        h, b, c = condition(m, latent[sl])
        x = cells[rows[sl]].astype(float)
        return h, b, c, x.mean(1), x.std(1)

    h, mean, sd, real, actual = [
        np.vstack(v)
        for v in zip(*(batch(i) for i in range(0, len(rows), 128)), strict=True)
    ]
    a = np.abs(mean - real)
    b = np.abs(sd - actual)
    groups_err = []
    for ix in (slice(1), slice(1, 2), slice(2, None)):
        groups_err.append(
            [float(op(r[:, ix])) for r in (a, b) for op in (np.mean, np.max)]
        )
    assert h.shape[1] == 742 and sd.min() >= 0 and np.isfinite(h).all()
    assert a[:, 2:].max() < 0.001 and b[:, 2:].max() < 0.001 and b[:, 0].max() < 0.001
    np.savez(
        d / "examples.npz",
        rows=rows,
        cells=cells,
        labels=labels,
        tune=tune,
        mean=mean,
        sd=sd,
        h=h,
        center=op.center,
        matrix=op.matrix,
        scale=control.std(0),
        groups=idx,
    )
    report = dict(
        panel=panel,
        seconds=time.perf_counter() - t,
        n=len(rows),
        cells=len(cells),
        control=len(bg),
        tune=int(tune.sum()),
        targets=len(idx),
        held=int((folds == 0).sum()),
        width=h.shape[1],
        error=groups_err,
        map_error=float(err),
    )
    print(report, flush=True)
    (d / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    for panel in screens:
        run(panel)
