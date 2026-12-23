"""Only synthetic cells are used in these tests."""

import numpy as np
import pytest

from src.evaluation import norman


@pytest.fixture
def cells():
    control = np.full((7, 2), 0.5)
    pred = {"C+D": np.ones((128, 2)), "A+B": np.ones((128, 2))}
    real = {"A+B": np.full((3, 2), 2.0), "C+D": np.full((9, 2), 4.0)}
    return pred, real, control


@pytest.fixture
def scores(monkeypatch):
    rows = [
        {
            "perturbation": label,
            "mse": d**2,
            "mae": d,
            "de_spearman_sig": -1.0,
            "pearson_delta": r,
            "discrimination_score_l1": p,
        }
        for label, d, r, p in [("A+B", 1.0, 0.7, 1.0), ("C+D", 3.0, 0.5, 0.5)]
    ]
    agg = [
        dict(statistic="count", **dict.fromkeys(norman.METRICS[1:], 2)),
        dict(
            statistic="mean",
            **{k: np.mean([r[k] for r in rows]) for k in norman.METRICS[1:]},
        ),
    ]
    monkeypatch.setattr(norman, "_cell_eval", lambda *args: (rows, agg))
    return rows, agg


def test_norman_uses_means_and_averages_l2_per_perturbation(cells, scores, tmp_path):
    result = norman.evaluate(*cells, tmp_path, 1)
    assert tuple(result) == norman.METRICS
    assert result == pytest.approx(
        {
            "l2": 2 * np.sqrt(2),
            "mse": 5.0,
            "mae": 2.0,
            "de_spearman_sig": -1.0,
            "pearson_delta": 0.6,
            "discrimination_score_l1": 0.75,
        }
    )


def test_norman_rejects_invalid_cells(cells, scores, tmp_path):
    pred, real, control = cells
    for invalid in [np.ones((127, 2)), np.ones((128, 3)), np.full((128, 2), np.nan)]:
        with pytest.raises(ValueError):
            norman.evaluate({**pred, "A+B": invalid}, real, control, tmp_path, 1)
    with pytest.raises(ValueError):
        norman.evaluate(pred, {"A+B": real["A+B"]}, control, tmp_path, 1)
    with pytest.raises(ValueError):
        norman.evaluate(pred, real, -control, tmp_path, 1)
    with pytest.raises(ValueError):
        norman.evaluate(pred, real, control, tmp_path, 0)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda rows, agg: rows.pop(),
        lambda rows, agg: rows[0].update(perturbation="C+D"),
        lambda rows, agg: rows[0].update(mse=np.nan),
        lambda rows, agg: rows[1].pop("mae"),
        lambda rows, agg: agg.pop(),
        lambda rows, agg: agg[1].update(de_spearman_sig=None),
        lambda rows, agg: agg[1].update(pearson_delta=np.inf),
        lambda rows, agg: agg[1].update(mse=1.0),
    ],
)
def test_norman_rejects_incomplete_or_invalid_results(cells, scores, corrupt, tmp_path):
    corrupt(*scores)
    with pytest.raises(ValueError):
        norman.evaluate(*cells, tmp_path, 1)


def test_norman_cell_eval_on_artificial_cells(tmp_path):
    pytest.importorskip("cell_eval")
    rng = np.random.default_rng(831)
    control = rng.uniform(0.1, 0.3, (128, 16)).astype(np.float32)
    pred, real = {}, {}
    for i, label in enumerate(["A+B", "C+D", "E+F"], start=1):
        real[label] = control[: 80 + i].copy()
        real[label][:, : i * 3] += 1.0
        pred[label] = control.copy()
        pred[label][:, : i * 3] += 0.9
    result = norman.evaluate(pred, real, control, tmp_path, 1)
    distances = [np.linalg.norm(pred[k].mean(0) - real[k].mean(0)) for k in real]
    assert result["l2"] == pytest.approx(np.mean(distances), abs=1e-5)
    assert result["de_spearman_sig"] == pytest.approx(1.0)
    assert result["discrimination_score_l1"] == pytest.approx(1.0)
    assert (tmp_path / "results.csv").is_file()
    assert (tmp_path / "agg_results.csv").is_file()
