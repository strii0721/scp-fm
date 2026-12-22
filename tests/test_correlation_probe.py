"""Checks for matched and other-condition correlation predictions."""

import csv
import json

import numpy as np
import pytest

from src.evaluation.correlation_probe import evaluate, summarize


def score(predictions, x, y, labels=("a", "b", "c")):
    return evaluate(
        predictions=predictions,
        x=x,
        y=y,
        labels=labels,
        case="B1",
        seed=17,
        line="cell1",
        source="exp_002",
    )


def test_target_determines_valid_pairs_and_other_mean_follows_rmse():
    pos = [0, 1, 2]
    neg = [2, 1, 0]
    flat = [7, 7, 7]
    x = np.zeros((3, 2, 3, 3))
    y = np.zeros_like(x)
    # The only valid pairs are (0,1) in X and (0,2) in Y.
    x[0, 0] = np.array([pos, pos, flat]).T
    y[0, 0] = np.array([pos, flat, neg]).T
    x[0, 1] = x[0, 0]
    y[1, 1] = y[0, 0]
    p = np.zeros((3, 2, 3))
    p[:, 0] = [[1, 0.5, 0], [1, -1, 0], [-1, 0, 0]]
    p[:, 1] = [[-1, -1, 1], [0, 0, 1], [0, 1, 1]]
    rows = score(p, x, y)
    assert len(rows) == 6
    json.dumps(rows, allow_nan=False)
    a, second, _, b = rows[:4]
    assert a["valid_x"] == a["valid_y"] == 1
    assert a["e_x"] == pytest.approx(0)
    assert a["e_y"] == pytest.approx(1.5)
    # b and c are constant in X. Their predictions must still be used for target a.
    assert a["e_x_other"] == pytest.approx(1)
    assert a["e_y_other"] == pytest.approx(0.5)
    assert [r["condition"] for r in a["others"]] == ["b", "c"]
    assert [r["e_x"] for r in a["others"]] == pytest.approx([0, 2])
    assert [r["e_y"] for r in a["others"]] == pytest.approx([0, 1])
    assert second["e_x"] == pytest.approx(2)
    assert second["valid_y"] == 0
    assert second["e_y"] is second["e_y_other"] is None
    assert b["e_x"] is b["e_x_other"] is None
    assert b["e_y"] == pytest.approx(1)
    assert all(r["e_x"] is None for r in b["others"])


def test_against_explicit_pearson_correlations():
    rng = np.random.default_rng(71)
    x, y = rng.normal(size=(2, 3, 4, 7, 5)).astype(np.float32)
    y[1, 3, :, 1] = 8
    x[2, 0, :, 0] = 2
    predictions = rng.uniform(-1, 1, size=(3, 4, 10)).astype(np.float32)
    indices = np.triu_indices(5, 1)
    for row in score(predictions, x, y):
        i, r = "abc".index(row["condition"]), row["repeat"]
        for name, target in (("x", x[i, r]), ("y", y[i, r])):
            with np.errstate(invalid="ignore"):
                corr = np.corrcoef(target.T)[indices]
            valid = np.isfinite(corr)
            assert row["valid_" + name] == valid.sum()
            losses = [
                np.sqrt(((p[valid] - corr[valid]) ** 2).mean())
                for p in predictions[:, r]
            ]
            assert row["e_" + name] == pytest.approx(losses.pop(i))
            assert row["e_" + name + "_other"] == pytest.approx(np.mean(losses))


def test_fold_pooling_seed_balance_and_source_isolation(tmp_path):
    def draw(line, case, condition, seed, repeat, val):
        return {
            "source": "exp_002",
            "case": case,
            "line": line,
            "condition": condition,
            "seed": seed,
            "repeat": repeat,
            "e_x": val,
            "e_x_other": val,
            "e_y": 0.1,
            "e_y_other": 0.2,
            "others": [{"condition": "d", "e_x": val, "e_y": 0.2}],
        }

    rows = [
        draw("l1", "B1", "a", 17, 0, 0.0),
        draw("l1", "B1", "a", 17, 1, None),
        draw("l1", "B1", "a", 43, 0, 1.0),
        draw("l1", "B1", "a", 43, 1, 1.0),
        draw("l1", "B1", "b", 17, 0, 0.5),
        draw("l1", "B2", "c", 17, 0, 2.0),
        draw("l2", "B1", "a", 17, 0, 0.0),
    ]
    rows.append({**rows[0], "source": "exp_013"})
    table = summarize(reversed(rows), tmp_path)
    assert table[0] == {
        "source": "exp_002",
        "e_x": 0.5,
        "e_x_other": 0.5,
        "e_y": 0.1,
        "e_y_other": 0.2,
    }
    assert table[1]["e_x"] == 0.0
    for file, count in [
        ("metrics", 2),
        ("cell_lines", 3),
        ("conditions", 5),
        ("seeds", 6),
        ("draws", 8),
        ("other_conditions", 8),
    ]:
        with (tmp_path / f"{file}.csv").open() as f:
            assert len(list(csv.DictReader(f))) == count
    with pytest.raises(ValueError, match="unique"):
        summarize([rows[0], rows[0]], tmp_path)


def test_reject_undefined_controls_and_bad_values():
    x = np.ones((3, 2, 5, 3))
    p = np.zeros((3, 2, 3))
    with pytest.raises(ValueError, match="distinct"):
        score(p, x, x, labels=("a", "a", "b"))
    with pytest.raises(ValueError, match="upper-triangle"):
        score(p[..., :2], x, x)
    p[2, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        score(p, x, x)
