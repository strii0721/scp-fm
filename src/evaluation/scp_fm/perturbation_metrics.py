"""Perturbation response evaluation metrics aligning SCP-FM with CellGemma and Pop-FM suites."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from src.evaluation.scp_fm.metrics import (
    compute_coexpression_error,
    compute_distribution_and_tail_metrics,
    compute_moment_metrics,
    safe_pearsonr,
)


def compute_perturbation_metrics(
    x_pred: np.ndarray,
    x_true: np.ndarray,
    x_ctrl: np.ndarray,
    deg_idx: np.ndarray | list[int],
    w1_max_points: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Compute perturbation delta correlation, Top-K DEG R^2/MMD^2/W1, co-expression, and tail metrics."""
    mu_pred = x_pred.mean(axis=0, dtype=np.float64)
    mu_true = x_true.mean(axis=0, dtype=np.float64)
    mu_ctrl = x_ctrl.mean(axis=0, dtype=np.float64)

    delta_pred = mu_pred - mu_ctrl
    delta_true = mu_true - mu_ctrl
    top20 = np.asarray(deg_idx[:20], dtype=np.int64)
    top100 = np.asarray(deg_idx[:100], dtype=np.int64)

    def _deg_r2(idx: np.ndarray) -> float:
        y_t = mu_true[idx]
        y_p = mu_pred[idx]
        denom = float(np.sum((y_t - y_t.mean()) ** 2))
        if denom < 1e-12:
            return 0.0
        return float(1.0 - np.sum((y_t - y_p) ** 2) / denom)

    def _deg_mmd_and_w1(idx: np.ndarray) -> tuple[float, float]:
        rng = np.random.default_rng(seed)
        k_len = len(idx)
        n = min(x_pred.shape[0], x_true.shape[0], w1_max_points)
        if n < 2 or k_len < 1:
            return 0.0, 0.0
        ip = rng.choice(x_pred.shape[0], size=n, replace=False) if x_pred.shape[0] > n else np.arange(n)
        it = rng.choice(x_true.shape[0], size=n, replace=False) if x_true.shape[0] > n else np.arange(n)
        u = np.asarray(x_true[it][:, idx], dtype=np.float64)
        v = np.asarray(x_pred[ip][:, idx], dtype=np.float64)

        d_uu = cdist(u, u, metric="sqeuclidean")
        d_vv = cdist(v, v, metric="sqeuclidean")
        d_uv = cdist(u, v, metric="sqeuclidean")
        gamma = 1.0 / float(k_len)
        k_uu = np.exp(-gamma * d_uu)
        k_vv = np.exp(-gamma * d_vv)
        k_uv = np.exp(-gamma * d_uv)
        np.fill_diagonal(k_uu, 0.0)
        np.fill_diagonal(k_vv, 0.0)
        denom = float(n * (n - 1))
        mmd2 = max(0.0, float(k_uu.sum() / denom + k_vv.sum() / denom - 2.0 * k_uv.mean()))

        d_euc = np.sqrt(np.maximum(d_uv, 0.0))
        r_ind, c_ind = linear_sum_assignment(d_euc)
        w1 = float(d_euc[r_ind, c_ind].mean())
        return mmd2, w1

    mmd20, w1_20 = _deg_mmd_and_w1(top20)
    mmd100, w1_100 = _deg_mmd_and_w1(top100)

    # Sign agreement on top DEGs where true shift is non-trivial.
    dir_match = float(np.mean(np.sign(delta_pred[top100]) == np.sign(delta_true[top100]))) if len(top100) > 0 else 0.0
    var_ratio_all = float(x_pred.var(axis=0).mean() / max(float(x_true.var(axis=0).mean()), 1e-8))
    var_ratio_deg = float(x_pred[:, top100].var(axis=0).mean() / max(float(x_true[:, top100].var(axis=0).mean()), 1e-8))

    out: dict[str, float] = {
        "pearson_delta_all": safe_pearsonr(delta_pred, delta_true),
        "pearson_delta_deg100": safe_pearsonr(delta_pred[top100], delta_true[top100]),
        "direction_match_top100": dir_match,
        "deg_r2_at_20": _deg_r2(top20),
        "deg_r2_at_100": _deg_r2(top100),
        "deg_mmd2_at_20": mmd20,
        "deg_mmd2_at_100": mmd100,
        "deg_w1_at_20": w1_20,
        "deg_w1_at_100": w1_100,
        "var_ratio_all": var_ratio_all,
        "var_ratio_deg100": var_ratio_deg,
    }
    out.update(compute_moment_metrics(x_pred, x_true, deg_idx))
    out.update(compute_coexpression_error(x_pred, x_true, deg_idx))
    out.update(compute_distribution_and_tail_metrics(x_pred, x_true, deg_idx, seed=seed))
    return out


def normalized_recovery(v_model: float, v_ctrl: float, v_upper: float, higher_is_better: bool = True) -> float:
    """Map metric value between zero-effect control floor and split-half noise ceiling."""
    if higher_is_better:
        denom = v_upper - v_ctrl
        return 0.0 if abs(denom) < 1e-12 else float((v_model - v_ctrl) / denom)
    denom = v_ctrl - v_upper
    return 0.0 if abs(denom) < 1e-12 else float((v_ctrl - v_model) / denom)
