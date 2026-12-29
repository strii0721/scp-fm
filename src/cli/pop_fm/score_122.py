"""Test compressed cross moments under the same four-sweep integer readout."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_107 import sample, spec
from src.cli.pop_fm.exp_115 import compare
from src.cli.pop_fm.exp_122 import diagnose, out
from src.cli.pop_fm.score_096 import measure, metrics, seeds, state
from src.cli.pop_fm.score_096 import out as prep
from src.cli.pop_fm.score_118 import covariance, fit_inputs
from src.nn.pop_fm.beta.sparse.covariance import Cross
from src.nn.scp_fm.log_chart import aligned_lift

keys = ["tau", "ordered4", "learned8", "ordered12", "learned12"]


def job(arg):
    a, v, _, ix = sample(arg)
    t = spec["tau"]
    b = t.model.codec
    s = state["stats"]
    ma, mv = measure(a, s), measure(v, s)
    d = t.hist.decoder(t.readout, b.basis, t.hist.encode(a), len(a), arg[2])
    z = b.encode(a)
    C = [covariance(b, z), covariance(b, b.encode(v))]
    values = []
    errors = []
    for k in keys:
        model = spec["cross"].get(k)
        w = model.expand(model.take(z)) if model else z.astype(float)
        full = aligned_lift(b, w)
        y = d.decode(full, 4)
        cy = covariance(b, b.encode(y))
        C.append(cy)
        my = measure(y, s)
        values.append([compare(my, u, y, x) for u, x in [(ma, a), (mv, v)]])
        errors.append(my["mean"][ix] - ma["mean"][ix])
    return values, errors, np.array(C, dtype="f")


def main():
    names = fit_inputs("validation")
    spec["cross"] = {k: Cross.load(out / f"{k}.npz") for k in keys[1:]}
    tasks = [
        (i, n, seed, r) for seed in seeds for r in range(2) for i, n in enumerate(names)
    ]
    with get_context("fork").Pool(int(os.getenv("WORKERS", "10"))) as pool:
        rows = []
        for row in pool.imap(job, tasks):
            rows.append(row)
            if len(rows) % 25 == 0:
                print("scored", len(rows))
    y, d, C = [
        np.array(x).reshape((6, len(names)) + np.shape(x[0]))
        for x in zip(*rows, strict=True)
    ]
    np.testing.assert_allclose(
        y[:, :, 0],
        np.load(prep.parent / "exp_120/scores.npz")["values"][:, :, 1],
        atol=1e-7,
    )
    C = C.astype(float)
    results = {}
    records = []
    for i, k in enumerate(keys):
        diag = diagnose(C[:, :, i + 2], C[:, :, 0], C[:, :, 1])
        records.append(diag)
        avg = y[:, :, i].mean((0, 1))
        q = diag.mean((0, 1))
        results[k] = dict(
            input=avg[0].tolist(),
            independent=avg[1].tolist(),
            target=float(np.mean(d[:, :, i] ** 2) ** 0.5),
            cross=float(q[0] / q[1]),
            cos=float(q[2]),
            mseA=float(q[5]),
            mseB=float(q[6]),
            recall=float(q[7]),
        )
        print(
            k, avg[:, [0, 1, 5, 9]].round(5), np.round([q[0] / q[1], q[2], *q[5:]], 5)
        )
    (out / "decode.json").write_text(json.dumps(results, indent=2))
    np.savez(
        out / "decode.npz",
        names=names,
        arms=keys,
        metrics=metrics + ["detection_count_fraction_w2", "standardized_slices"],
        values=y,
        errors=d,
        covariance=records,
    )


if __name__ == "__main__":
    main()
