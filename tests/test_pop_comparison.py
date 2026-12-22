"""Control cross-series weighting and per-draw decomposition."""

import json

import numpy as np
import pytest

from scripts.compare_pop_series import (
    decomposition,
    indexed,
    reference_check,
    score_check,
)
from scripts.verify_pop_series import paired_scores


@pytest.mark.parametrize("archived", [True, False])
def test_indexed_knockdowns_only(tmp_path, archived):
    directory = tmp_path / "summary"
    directory.mkdir()
    header = "case,seed,line,condition,repeat"
    row = "B1,17,a,gene,0"
    if archived:
        header += ",control"
        row += ",False\nB1,17,a,non-targeting,0,True"
    (directory / "draws.csv").write_text(f"{header}\n{row}\n")
    assert list(indexed(tmp_path)) == [("B1", "17", "a", "gene", "0")]


def test_decomposition():
    full, centered = {}, {}
    for i, (a, b) in enumerate([(5, 3), (13, 5), (10, 8)]):
        key = ("B1", "1", "a" if i < 2 else "b", str(i), "0")
        full[key] = {"draw_hash": "x", "noise_hash": "z", "generated_holdout_sw2": a}
        centered[key] = {"draw_hash": "x", "noise_hash": "z", "pop_centered_sw2": b}
    overall = list(decomposition(full, centered, centered))[-1]
    assert overall["line"] == "overall"
    assert overall["projected_mean"] == pytest.approx(((4 + 12) / 2 + 6) / 2)
    assert overall["mean_share"] == pytest.approx((16 + 144 + 2 * 36) / (25 + 169 + 2 * 100))
    assert np.isclose(overall["mean_square"] + overall["centered_square"], overall["full_square"])
    full[key]["noise_hash"] = "other"
    with pytest.raises(ValueError, match="Different cells or noise"):
        list(decomposition(full, centered, centered))


def test_reference_positions_and_numeric_gaps(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    pos = np.arange(12).reshape(1, 3, 2, 2)
    score = np.ones((1, 3, 2))
    np.savez(a, x_positions=pos, x_sw2=score)
    np.savez(b, x_positions=pos, x_sw2=score + 1e-7)
    check = reference_check(a, b)
    assert check["reference_draws"] == 3
    assert check["max_abs_sw2_gap"] == pytest.approx(1e-7)
    np.savez(b, x_positions=pos + 1, x_sw2=score)
    with pytest.raises(ValueError, match="Different reference cells"):
        reference_check(a, b)


def _expanded_draws(columns=1):
    scores = {
        "x_positions": np.arange(24).reshape(2, 3, 2, 2),
        "x_sw2": np.ones((2, 3, 2)),
        "x_w2": np.full((2, 3, 2), 2.0),
    }
    for metric in ("centered_sw2", "variance_mae", "zero_mae", "corr_rmse"):
        scores["x_" + metric] = np.ones((2, 3, columns))
    scores["x_corr_rmse"][0, :, 0] = np.nan
    return scores


@pytest.mark.parametrize("left,right", [(0, 1), (1, 0), (1, 1), (0, 2), (1, 2), (2, 1), (2, 2)])
def test_reference_check_across_formats(tmp_path, left, right):
    paths = tmp_path / "a.npz", tmp_path / "b.npz"
    for i, columns in enumerate((left, right)):
        # Zero is the oldest SW2-only format. These two legacy formats have six metrics.
        scores = _expanded_draws(columns or 1)
        scores["x_sw2"] += i * 0.125
        if not columns:
            scores = {k: scores[k] for k in ("x_positions", "x_sw2")}
        np.savez(paths[i], **scores)
    check = reference_check(*paths)
    assert check["reference_draws"] == 6
    assert check["max_abs_sw2_gap"] == pytest.approx(0.125)


@pytest.mark.parametrize(
    "previous", ["sw2", "mixed", "paired", "holdout", "seven", "eight", "nine"]
)
def test_reference_check_aligns_holdout_column_across_formats(tmp_path, previous):
    old, current = tmp_path / "old.npz", tmp_path / "current.npz"
    scores = _expanded_draws(2 if previous == "paired" else 1)
    # The earlier X column differs deliberately. Y is always the final column.
    scores["x_sw2"][:, :, 0] = 100
    if previous == "sw2":
        scores = {k: scores[k] for k in ("x_positions", "x_sw2")}
    elif previous in ("holdout", "seven", "eight", "nine"):
        for key in ("x_sw2", "x_w2"):
            scores[key] = scores[key][..., -1:]
    if previous in ("seven", "eight", "nine"):
        scores["x_centered_w2"] = np.full((2, 3, 1), 1.5)
    if previous in ("eight", "nine"):
        scores["x_mean_l2"] = np.full((2, 3, 1), np.sqrt(1.75))
    if previous == "nine":
        scores["x_mmd2"] = np.full((2, 3, 1), -0.05)
    np.savez(old, **scores)
    scores = _expanded_draws()
    scores["x_sw2"] = np.full((2, 3, 1), 1.125)
    scores["x_w2"] = scores["x_w2"][..., -1:]
    scores["x_centered_w2"] = np.full((2, 3, 1), 1.5)
    scores["x_mean_l2"] = np.full((2, 3, 1), np.sqrt(1.75))
    scores["x_mmd2"] = np.full((2, 3, 1), -0.125)
    np.savez(current, **scores)
    for a, b in ((old, current), (current, old)):
        check = reference_check(a, b)
        assert check["reference_draws"] == 6
        assert check["max_abs_sw2_gap"] == pytest.approx(0.125)


@pytest.mark.parametrize(
    "metric,invalid",
    [
        ("x_zero_mae", None),
        ("x_w2", np.ones((2, 3, 1))),
        ("x_centered_sw2", np.ones((2, 3, 2))),
        ("x_variance_mae", np.full((2, 3, 1), np.nan)),
        ("x_corr_rmse", np.array([[[0], [np.nan], [0]], [[1], [1], [1]]])),
        ("x_corr_rmse", np.full((2, 3, 1), np.inf)),
    ],
)
def test_reference_check_rejects_partial_expanded_archives(tmp_path, metric, invalid):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    scores = _expanded_draws()
    np.savez(a, **scores)
    if invalid is None:
        del scores[metric]
    else:
        scores[metric] = invalid
    np.savez(b, **scores)
    with pytest.raises(ValueError, match="reference"):
        reference_check(a, b)


@pytest.mark.parametrize("value", [np.full((2, 3, 1), np.nan), np.ones((2, 3, 2))])
@pytest.mark.parametrize("metric", ["x_centered_w2", "x_mean_l2", "x_mmd2"])
def test_new_full_gene_references_require_single_finite_column(tmp_path, value, metric):
    old, new = tmp_path / "old.npz", tmp_path / "new.npz"
    scores = _expanded_draws()
    for key in ("x_sw2", "x_w2"):
        scores[key] = scores[key][..., -1:]
    np.savez(old, **scores)
    if metric in ("x_mean_l2", "x_mmd2"):
        scores["x_centered_w2"] = np.full((2, 3, 1), 1.5)
    if metric == "x_mmd2":
        scores["x_mean_l2"] = np.full((2, 3, 1), np.sqrt(1.75))
    scores[metric] = value
    np.savez(new, **scores)
    with pytest.raises(ValueError, match="reference"):
        reference_check(old, new)


def test_two_column_references_reject_a_partially_missing_side(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    scores = _expanded_draws(2)
    np.savez(a, **scores)
    scores["x_corr_rmse"][0, 1, 1] = np.nan
    np.savez(b, **scores)
    with pytest.raises(ValueError, match="reference"):
        reference_check(a, b)


def test_repeated_pop_scores():
    row = {"control": "False", "draw_hash": "xy", "noise_hash": "z"}
    for name in ("centered_sw2", "variance_mae", "zero_mae", "corr_rmse"):
        row["pop_" + name] = "0.1"
    a, b = {"sample": row}, {"sample": dict(row, pop_zero_mae="0.10001")}
    metrics = list(score_check(a, b))
    assert [r["nonzero_differences"] for r in metrics] == [0, 0, 1, 0]
    assert metrics[2]["max_abs_gap"] == pytest.approx(1e-5)
    b["sample"]["noise_hash"] = "other"
    with pytest.raises(ValueError, match="Different repeated samples"):
        list(score_check(a, b))


def test_paired_scores_reject_missing_and_duplicate_draws(tmp_path):
    prefix = {"a": np.zeros((2, 2, 3))}
    score = {
        "sample_key": "a",
        "line": "l",
        "condition": "knockdown",
        "repeat": 0,
        "draw_hash": "cells",
        "noise_hash": "noise",
    }
    second = dict(score, repeat=1)
    path = tmp_path / "scores.json"
    path.write_text(json.dumps([score, second, {"control": True}]))
    assert len(paired_scores(tmp_path, prefix)) == 2
    for rows in ([score], [score, score], [score, dict(second, repeat=2)]):
        path.write_text(json.dumps(rows))
        with pytest.raises(ValueError, match="Unexpected"):
            paired_scores(tmp_path, prefix)
