"""Reusable evaluators, with no model fitting, GPU, or saved experiment outputs."""

import numpy as np
import pytest
import torch

from src.data.pop_dataset import sample_pair
from src.evaluation import LatentEvaluator, ReconstructionEvaluator, pop_evaluator
from src.evaluation.pop_fm_eval import METRIC_FIELDS, SCORE_FIELDS
from src.evaluation.pop_reference import threshold
from src.evaluation.reconstruction_report import _decisions, round_means
from src.utils.config import load_config


def setup_inputs():
    rng = np.random.default_rng(43)
    x = rng.integers(0, 5, (31, 7)).astype(np.float32)
    order = rng.permutation(len(x))
    pools = (order[:14], order[14:])
    ids = sample_pair(pools, 4, 3, [21])
    stats = {
        "selected": np.array([1, 2, 3, 4]),
        "mean": x.mean(axis=0),
        "components": np.eye(7)[:3],
        "directions": np.eye(3),
    }
    cfg = load_config("configs/experiments/exp_002.yaml")
    cfg["evaluation"]["reference"].update(repeats=20, batch_size=7)
    return ReconstructionEvaluator(cfg), x, pools, ids, stats


def test_dispatch_and_gene_outside_pca():
    assert isinstance(pop_evaluator({"evaluation": {"task": "latent"}}), LatentEvaluator)
    assert isinstance(
        pop_evaluator({"evaluation": {"task": "reconstruction"}}), ReconstructionEvaluator
    )
    with pytest.raises(ValueError):
        pop_evaluator({"evaluation": {"task": "other"}})
    evaluator, cells, _, ids, stats = setup_inputs()
    x = cells[ids[0]]
    z = x.copy()
    z[..., -1] += 2
    scores = evaluator.score(z, x, x, stats)
    assert set(scores) == set(SCORE_FIELDS)
    for field, values in scores.items():
        np.testing.assert_allclose(values, 2 if field.endswith("_w2") else 0, atol=1e-12)


def test_shared_c_six_bounds_match_direct_scoring():
    evaluator, cells, pools, ids, stats = setup_inputs()
    x, y = cells[ids]
    positions, references = evaluator.references(cells, pools, ids, stats, stream=[80])
    # Materialize each C only in this tiny fixture. No projection or gene cache.
    c = cells[np.concatenate([pools[s][positions[:, :, s]] for s in range(2)], axis=2)]
    direct = evaluator.score(c.reshape(-1, 4, 7), x.repeat(20, axis=0), y.repeat(20, axis=0), stats)
    metrics = evaluator.evaluate_condition(y, cells, pools, ids, stats, stream=[80])
    assert set(metrics) == set(references) == set(METRIC_FIELDS)
    for name, columns in METRIC_FIELDS.items():
        table = np.stack([direct[col].reshape(3, 20) for col in columns], axis=2)
        np.testing.assert_allclose(references[name], table, atol=1e-12)
        # 19th sorted value, no interpolation. Take max only after averaging rounds.
        tau = np.sort(table.mean(axis=0).max(axis=1))[18]
        assert metrics[name]["tau"] == pytest.approx(tau)
        assert metrics[name]["supported"] == (metrics[name]["t_model"] <= tau)
        assert metrics[name]["holdout"] == pytest.approx(0, abs=1e-12)
        assert (metrics[name]["input"] is None) == (len(columns) == 1)
    # Replace predictions, keeping the exact same calibration.
    changed = evaluator.evaluate_condition(x, cells, pools, ids, stats, stream=[80])
    for name in metrics:
        assert changed[name]["tau"] == metrics[name]["tau"]


def test_missing_corr_rounds_do_not_change_other_metrics():
    evaluator, cells, pools, ids, stats = setup_inputs()
    cells[pools[1]] = 0
    scores = evaluator.evaluate_condition(cells[ids[0]], cells, pools, ids, stats, stream=[10])
    assert scores["corr_rmse"]["supported"] is scores["corr_rmse"]["tau"] is None
    assert all(r["tau"] is not None for m, r in scores.items() if m != "corr_rmse")
    model = np.array([[np.nan], [0.125]])
    refs = np.array([[[np.nan], [np.nan]], [[0.15], [0.25]]])
    a, b = round_means("corr_rmse", model, refs, 2)
    np.testing.assert_array_equal(a, [0.125])
    np.testing.assert_array_equal(b, [[0.15], [0.25]])
    refs[0, 1] = 0
    with pytest.raises(ValueError, match="unpaired"):
        round_means("corr_rmse", model, refs, 2)
    with pytest.raises(ValueError, match="overlap"):
        evaluator.references(cells, (pools[0], pools[0]), ids, stats, stream=[10])


def test_equal_line_weights_before_reference_quantile():
    spec = {"repeats": 2, "quantile": 0.5}
    lines = [dict.fromkeys(SCORE_FIELDS, 1.0) | {"line": line} for line in ("A", "B")]
    conditions, real = [], {}
    for line, gene, values in [("A", "x", [8, 0]), ("A", "y", [0, 4]), ("B", "z", [0, 6])]:
        conditions.append({"line": line, "condition": gene, **dict.fromkeys(SCORE_FIELDS, 1.0)})
        for metric, columns in METRIC_FIELDS.items():
            real[metric, line, gene] = np.repeat(np.array(values)[:, None], len(columns), axis=1)
    decisions, _, _ = _decisions(conditions, lines, real, spec)
    # A averages to (4, 2). B averages to (0, 6). The two reference values are 2 and 4.
    assert all(d["tau"] == 2 for d in decisions.values())
    conditions[-1]["corr_rmse"] = None
    decisions, _, _ = _decisions(conditions, lines, real, spec)
    assert decisions["corr_rmse"]["missing_lines"] == ["B"]
    assert decisions["corr_rmse"]["tau"] is None
    assert threshold([0.25], [[0.25]], 0.95)["supported"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_cuda_batched_reference_matches_cpu_at_full_gene_dimension():
    # The shape is realistic but every value is synthetic.
    rng = np.random.default_rng(710)
    cells = rng.integers(0, 5, size=(512, 6836), dtype=np.uint8).astype(np.float32)
    pools = (np.arange(256), np.arange(256, 512))
    ids = sample_pair(pools, 128, 1, [16])
    directions = rng.normal(size=(50, 256))
    stats = {
        "mean": cells.mean(axis=0),
        "components": np.eye(50, 6836, dtype=np.float32),
        "directions": directions / np.linalg.norm(directions, axis=0),
        "selected": np.arange(200),
    }
    cfg = load_config("configs/experiments/exp_002.yaml")
    cfg["evaluation"]["reference"].update(repeats=4, batch_size=3)
    evaluator = ReconstructionEvaluator(cfg)
    pos, scores = evaluator.references(cells, pools, ids, stats, stream=[29], device="cuda")
    c = cells[np.concatenate([pools[s][pos[0, :, s]] for s in range(2)], axis=1)]
    direct = evaluator.score(c, *(cells[side].repeat(4, axis=0) for side in ids), stats)
    for name, columns in METRIC_FIELDS.items():
        truth = np.column_stack([direct[col] for col in columns])
        np.testing.assert_allclose(scores[name][0], truth, atol=2e-6, rtol=1e-5)
