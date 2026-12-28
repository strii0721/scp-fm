"""Screen pairwise context predictions with no access to validation responses."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from src.nn.sc_fm.pair_regression import assess, design, fit, metrics, names

root = Path("../scp-fm/outputs")
bank = root / "exp_221"
out = root / "exp_222"
panels = ["H1", "Chromatin_Modifiers", "Metabolic_Enzymes"]


def sources(panel, include_queries=False):
    d = bank / panel
    audit = np.load(d / "audit.npz")
    n = int(audit["sizes"][0])
    ids = audit["idx"][: None if include_queries else n]
    features = []
    stats = []
    for i in range(2):
        f = np.load(d / f"half_{i}.npz")
        features.append(f["features"][: len(ids)])
        stats.append(f["stats"])
        np.testing.assert_array_equal(ids, f["idx"][: len(ids)])
    inputs = design((features[0] + features[1]) / 2, np.mean(stats, 0), ids)
    with np.load(root / "exp_137" / panel / "training.npz") as h:
        means = h["full"][:, 0, : inputs.shape[1]].copy().astype(float)
        weights = h["weights"]
    with np.load(root / "exp_137" / panel / "model" / "descriptor.npz") as desc:
        np.testing.assert_array_equal(desc["idx"], ids[:n])
        np.testing.assert_array_equal(desc["genes"][ids], audit["names"][: len(ids)])
    assert len(means) == n
    return ids, means, weights, inputs


def screen(panel):
    t = time.perf_counter()
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    idx, means, w, x = sources(panel)
    n = len(idx)
    r = np.empty((3, n, len(names), len(metrics)))
    folds = np.full((3, n), -1)
    for i in range(3):
        for j, q in enumerate(
            np.array_split(np.random.default_rng(19601 + i).permutation(n), 5)
        ):
            a = np.setdiff1d(np.arange(n), q)
            common, y, z = fit(a, q, idx, w, means, x)
            r[i, q] = assess(means[q] - common, y, idx[q], z).swapaxes(0, 1)
            folds[i, q] = j
        print(
            panel, i, round(time.perf_counter() - t, 2), r[i, :, :, 0].mean(0).round(5)
        )
    assert np.min(folds) >= 0 and np.isfinite(r).all()
    np.savez(d / "cv.npz", values=r, folds=folds, idx=idx, arms=names, metrics=metrics)
    loss = r[..., 0].mean((0, 1))
    return loss / loss[0]


def select():
    rows = []
    for s in panels:
        a = np.load(out / s / "cv.npz")
        np.testing.assert_array_equal(a["arms"], names)
        loss = a["values"][..., 0].mean((0, 1))
        rows.append(loss / loss[0])
    avg = np.mean(rows, 0)
    answer = dict(
        arms=names,
        chosen=names[np.argmin(avg)],
        novel=names[2 + np.argmin(avg[2:])],
        scores=avg.tolist(),
        panel=np.array(rows).tolist(),
    )
    print(answer["chosen"], answer["novel"], avg.round(5))
    (out / "decision.json").write_text(json.dumps(answer, indent=2))


if __name__ == "__main__":
    for s in sys.argv[1:] or panels:
        screen(s)
    if len(sys.argv) == 1 or all((out / k / "cv.npz").is_file() for k in panels):
        select()
