"""Post hoc numeric audit of zero-frequency errors. Does not modify any score."""

import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.cli.pop_fm.exp_270 import OUT, PANELS, cohort, decode_gamma
from src.data.pop_fm.observed import CONFIG as C
from src.data.pop_fm.observed import ROLES, save_json
from src.evaluation.pop_fm.metrics.pop_w2 import _squared_distances
from src.nn.pop_fm.gamma.geometry import GeometricMoments


def zero_diagnostic(x, y, p, seeds):
    """Identify source rows for *evaluation*, never as input to the model."""
    if len(x) != len(y):
        raise ValueError("cannot biject supports of different sizes")
    row, col = linear_sum_assignment(_squared_distances(y, x))
    np.testing.assert_array_equal(row, np.arange(len(y)))
    expected = x[col]
    original, decoded = expected == 0, y == 0
    false_pos, false_neg = original & ~decoded, ~original & decoded
    residual = y[false_pos]
    reference = original.mean(0)

    def error(z):
        return np.abs(z.mean(0) - reference).mean()

    values = []
    for seed in seeds:
        index = np.random.default_rng(seed).choice(len(y), len(x), p=p)
        values.append([error(decoded[index]), error(original[index])])
    return {
        "false_positive": int(false_pos.sum()),
        "false_negative": int(false_neg.sum()),
        "n": int(original.size),
        "zeros": int(original.sum()),
        "small_positive": int((residual < 0.01).sum()),
        "p_deviation": float(np.abs(p - 1 / len(y)).max()),
        "max_residual": float(residual.max(initial=0)),
        "matched_rms": float(
            np.linalg.norm(expected.astype(float) - y) / np.sqrt(len(x))
        ),
        "unaltered": float(error(decoded)),
        "replay": np.asarray(values).tolist(),
    }


def audit(panel):
    path = OUT / panel
    x, genes, info = cohort(panel)
    model = GeometricMoments(len(genes))
    source = json.loads((path / "summary.json").read_text())
    assert all(source[k] == info[k] for k in ("counts", "conditions", "input_hash"))
    prefix = [C["score_seed"], list(C["datasets"]).index(panel), ROLES.index("test")]
    axis = source["metrics"].index("zero_mae")
    scores = np.concatenate(
        [np.load(path / f"gamma_{s}.npz")["a"][:, :, axis] for s in C["seeds"]], axis=1
    )
    rows = []
    for j, ref in enumerate(x):
        seeds = [[*prefix, j, 1, s, t] for s in C["seeds"] for t in range(C["draws"])]
        y, p, _ = decode_gamma(model, model.flat(model.encode(ref)))
        rows.append(zero_diagnostic(ref, y, p, seeds))
    a = np.asarray([r["replay"] for r in rows])
    np.testing.assert_allclose(scores, a[:, :, 0], rtol=0, atol=1e-12)
    total = {
        k: sum(r[k] for r in rows)
        for k in ("false_positive", "false_negative", "n", "zeros", "small_positive")
    }
    result = {
        "counts": total,
        "paired": a.mean(axis=(0, 1)).tolist(),
        "by_seed": a.mean(axis=0).reshape(3, 4, 2).mean(1).tolist(),
        "threshold": source["tau"][axis],
        "draws": int(scores.size),
        "max_deviation": float(np.abs(scores - a[:, :, 0]).max()),
        "max_residual": max(r["max_residual"] for r in rows),
        "max_mass_deviation": max(r["p_deviation"] for r in rows),
    }
    save_json(path / "zero_audit.json", {"summary": result, "rows": rows, **info})
    print(panel, result, flush=True)


if __name__ == "__main__":
    for panel in PANELS:
        audit(panel)
