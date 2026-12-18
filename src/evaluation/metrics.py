"""Label-free population fidelity metrics for Pop-FM validation (Section 4.1)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def safe_pearsonr(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Compute Pearson correlation safely even when inputs have near-zero variance."""
    a_f = np.asarray(a, dtype=np.float64).ravel()
    b_f = np.asarray(b, dtype=np.float64).ravel()
    if a_f.size < 2:
        return 0.0
    a_c = a_f - a_f.mean()
    b_c = b_f - b_f.mean()
    denom = np.sqrt((a_c * a_c).sum() * (b_c * b_c).sum())
    if denom < eps:
        return 0.0
    return float(np.clip((a_c * b_c).sum() / denom, -1.0, 1.0))


def compute_moment_metrics(
    x_pred: np.ndarray,
    x_eval: np.ndarray,
    marker_idx: np.ndarray | list[int],
) -> dict[str, float]:
    """Metric 2: gene-wise mean & variance Pearson correlations on all genes and markers."""
    mu_p = x_pred.mean(axis=0, dtype=np.float64)
    mu_e = x_eval.mean(axis=0, dtype=np.float64)
    var_p = x_pred.var(axis=0, dtype=np.float64)
    var_e = x_eval.var(axis=0, dtype=np.float64)

    idx = np.asarray(marker_idx, dtype=np.int64)
    return {
        "r_mean_all": safe_pearsonr(mu_p, mu_e),
        "r_var_all": safe_pearsonr(var_p, var_e),
        "r_mean_deg": safe_pearsonr(mu_p[idx], mu_e[idx]),
        "r_var_deg": safe_pearsonr(var_p[idx], var_e[idx]),
    }


def _corr_matrix(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute feature-by-feature Pearson correlation matrix robustly."""
    x = np.asarray(mat, dtype=np.float64)
    x_c = x - x.mean(axis=0, keepdims=True)
    std = np.sqrt((x_c * x_c).sum(axis=0, keepdims=True))
    normed = x_c / np.maximum(std, eps)
    corr = normed.T @ normed
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def compute_coexpression_error(
    x_pred: np.ndarray,
    x_eval: np.ndarray,
    marker_idx: np.ndarray | list[int],
) -> dict[str, float]:
    """Metric 3: co-expression correlation matrix discrepancy on Top-K marker genes."""
    idx = np.asarray(marker_idx, dtype=np.int64)
    c_pred = _corr_matrix(x_pred[:, idx])
    c_eval = _corr_matrix(x_eval[:, idx])
    diff = c_pred - c_eval
    k = len(idx)
    frob = float(np.linalg.norm(diff, ord="fro"))
    mask = ~np.eye(k, dtype=bool)
    off_rmse = float(np.sqrt(np.mean(diff[mask] ** 2))) if k > 1 else 0.0
    return {
        "e_corr_rmse": off_rmse,
        "e_corr_frob": frob,
    }


def _unbiased_rbf_mmd2(x: np.ndarray, y: np.ndarray, sigmas: list[float]) -> float:
    """Unbiased multi-scale RBF Maximum Mean Discrepancy squared."""
    n = x.shape[0]
    m = y.shape[0]
    if n < 2 or m < 2:
        return 0.0
    d_xx = cdist(x, x, metric="sqeuclidean")
    d_yy = cdist(y, y, metric="sqeuclidean")
    d_xy = cdist(x, y, metric="sqeuclidean")

    mmd_total = 0.0
    for sig in sigmas:
        gamma = 1.0 / (2.0 * (sig ** 2) + 1e-12)
        k_xx = np.exp(-gamma * d_xx)
        k_yy = np.exp(-gamma * d_yy)
        k_xy = np.exp(-gamma * d_xy)
        np.fill_diagonal(k_xx, 0.0)
        np.fill_diagonal(k_yy, 0.0)
        term_xx = k_xx.sum() / float(n * (n - 1))
        term_yy = k_yy.sum() / float(m * (m - 1))
        term_xy = 2.0 * k_xy.mean()
        mmd_total += max(0.0, float(term_xx + term_yy - term_xy))
    return mmd_total / float(len(sigmas))


def _wasserstein_2_empirical(x: np.ndarray, y: np.ndarray, max_points: int = 1024, seed: int = 0) -> float:
    """Exact empirical 2-Wasserstein distance via Hungarian assignment on matched point clouds."""
    n = min(x.shape[0], y.shape[0], max_points)
    if n < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    idx_x = rng.choice(x.shape[0], size=n, replace=False) if x.shape[0] > n else np.arange(n)
    idx_y = rng.choice(y.shape[0], size=n, replace=False) if y.shape[0] > n else np.arange(n)
    cost = cdist(x[idx_x], y[idx_y], metric="sqeuclidean")
    row_ind, col_ind = linear_sum_assignment(cost)
    return float(np.sqrt(max(0.0, float(cost[row_ind, col_ind].mean()))))


def compute_distribution_and_tail_metrics(
    x_pred: np.ndarray,
    x_eval: np.ndarray,
    marker_idx: np.ndarray | list[int],
    pca_dim: int = 50,
    knn_k: int = 10,
    tail_frac: float = 0.10,
    w2_max_points: int = 1024,
    seed: int = 42,
) -> dict[str, float]:
    """Metrics 4 & 5: joint PCA-space MMD^2 / W2 plus DEG tail quantiles and k-NN tail distance."""
    idx = np.asarray(marker_idx, dtype=np.int64)
    q05_p = np.quantile(x_pred[:, idx], 0.05, axis=0)
    q05_e = np.quantile(x_eval[:, idx], 0.05, axis=0)
    q95_p = np.quantile(x_pred[:, idx], 0.95, axis=0)
    q95_e = np.quantile(x_eval[:, idx], 0.95, axis=0)

    n_comp = min(pca_dim, x_eval.shape[0] - 1, x_eval.shape[1])
    if n_comp < 2:
        z_eval = np.asarray(x_eval, dtype=np.float64)
        z_pred = np.asarray(x_pred, dtype=np.float64)
    else:
        pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=seed)
        z_eval = pca.fit_transform(x_eval)
        z_pred = pca.transform(x_pred)

    # Median heuristic pairwise Euclidean scale inside z_eval.
    rng = np.random.default_rng(seed)
    sub_n = min(512, z_eval.shape[0])
    sub_idx = rng.choice(z_eval.shape[0], size=sub_n, replace=False) if z_eval.shape[0] > sub_n else np.arange(sub_n)
    d_sub = cdist(z_eval[sub_idx], z_eval[sub_idx], metric="euclidean")
    tri = d_sub[np.triu_indices(sub_n, k=1)]
    sigma_med = float(np.median(tri)) if tri.size > 0 and np.median(tri) > 1e-6 else 1.0
    sigmas = [sigma_med * m for m in (0.5, 1.0, 2.0, 5.0, 10.0)]

    mmd2 = _unbiased_rbf_mmd2(z_pred, z_eval, sigmas=sigmas)
    w2 = _wasserstein_2_empirical(z_pred, z_eval, max_points=w2_max_points, seed=seed)

    # Metric 5 (part 2): 10-NN low-density tail subset chamfer recovery in PCA space.
    eff_k = min(knn_k, max(1, z_eval.shape[0] - 1))
    nn_eval = NearestNeighbors(n_neighbors=eff_k + 1, metric="euclidean").fit(z_eval)
    dists_eval, _ = nn_eval.kneighbors(z_eval)
    kth_dist = dists_eval[:, -1]
    n_tail = max(1, int(np.ceil(tail_frac * z_eval.shape[0])))
    tail_indices = np.argsort(kth_dist)[-n_tail:]
    z_tail = z_eval[tail_indices]

    nn_pred = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(z_pred)
    d_tail_to_pred, _ = nn_pred.kneighbors(z_tail)
    d_tail = float(d_tail_to_pred.mean())

    return {
        "mmd2_pca": mmd2,
        "w2_pca": w2,
        "r_q05_deg": safe_pearsonr(q05_p, q05_e),
        "r_q95_deg": safe_pearsonr(q95_p, q95_e),
        "d_tail": d_tail,
    }


def evaluate_population_pair(
    x_pred: np.ndarray,
    x_eval: np.ndarray,
    marker_idx: np.ndarray | list[int],
    seed: int = 42,
) -> dict[str, float]:
    """Compute all distributional reconstruction metrics (Metrics 2-5) for ``(x_pred, x_eval)``."""
    out: dict[str, float] = {}
    out.update(compute_moment_metrics(x_pred, x_eval, marker_idx))
    out.update(compute_coexpression_error(x_pred, x_eval, marker_idx))
    out.update(compute_distribution_and_tail_metrics(x_pred, x_eval, marker_idx, seed=seed))
    return out


def compute_center_redundancy(kernel_weights: np.ndarray, eps: float = 1e-8) -> dict[str, float]:
    """Metric 6: mean absolute off-diagonal correlation across S kernel activation columns."""
    w = np.asarray(kernel_weights, dtype=np.float64)  # (N, S)
    s_centers = w.shape[1]
    corr = _corr_matrix(w, eps=eps)
    mask = ~np.eye(s_centers, dtype=bool)
    mean_abs_corr = float(np.mean(np.abs(corr[mask]))) if s_centers > 1 else 0.0
    active_frac = float(np.mean(w.max(axis=0) > 0.05))
    return {
        "rho_kappa": mean_abs_corr,
        "active_center_frac": active_frac,
    }


def compute_subsampling_invariance(
    p_samples: np.ndarray,
    p_ref: np.ndarray,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Metric 1: relative & Frobenius Bias(N) and Var(N) across B repeated subset draws."""
    # p_samples: (B, S+1, d), p_ref: (S+1, d)
    p_mean = p_samples.mean(axis=0)
    ref_norm = float(np.linalg.norm(p_ref))
    bias_frob = float(np.linalg.norm(p_mean - p_ref))
    var_frob = float(np.mean(np.sum((p_samples - p_mean[None, :, :]) ** 2, axis=(1, 2))))
    return {
        "bias_frob": bias_frob,
        "var_frob": var_frob,
        "bias_rel": bias_frob / (ref_norm + eps),
        "var_rel": var_frob / (ref_norm ** 2 + eps),
    }
