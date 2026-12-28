"""Condition kernels and training-only constrained stacking on held-out interventions."""

import numpy as np
from scipy.optimize import minimize

from src.nn.sc_fm.nu_condition import partitions, rows


def descriptors(banks, abundance):
    """Per-gene standardization over external reference conditions only."""
    views = {}
    use = []
    for j, bank in enumerate(banks):
        a = bank["values"].astype(float).mean(2)
        reliable = np.sqrt(np.clip(bank["reliability"].T, 0, 1))
        use.append(np.asarray(bank["usable"], bool))
        for k in [0, 1]:
            x = a[:, k].T
            z = rows(x - x.mean(1, keepdims=True)) * use[-1][:, None]
            views[j, k] = z
            if k == 1:
                views[j, 2] = z * reliable[:, k, None]
    result = {}
    for name, keys in [("trio", [0, 1, 2]), ("aux", [3]), ("all", [0, 1, 2, 3])]:
        for k, suffix in enumerate(["raw", "adjusted", "weighted"]):
            y = np.column_stack([views[j, k] for j in keys])
            if k == 2:
                value = y / np.sqrt(len(keys))
            else:
                value = rows(y)
            result[name + "_" + suffix] = value @ value.T
    x = rows(np.asarray(abundance, dtype=float))
    result["control"] = x @ x.T
    return result, np.stack(use, axis=-1)


def prepare_grams(gram):
    result = {}
    for name, g in gram.items():
        d = np.diag(g)
        for mode in ["linear", "square", "rbf"]:
            if mode == "linear":
                k = g
            elif mode == "square":
                k = g * g
            else:
                k = np.exp(-(d[:, None] + d[None, :] - 2 * g).clip(0))
                k[d <= 0] = 0
                k[:, d <= 0] = 0
            result[name + "_" + mode] = k
    return result


def operators(gram, profiles, fit, query):
    """Indices refer to a common array, with supervised targets first."""
    if np.intersect1d(fit, query).size:
        raise ValueError("A supervised target is used as a query")
    m = len(fit)
    profile = np.zeros((len(query), m))
    blocks = list(partitions(m, "profile"))
    for a, b in blocks:
        ids = np.r_[fit[a], query]
        v = profiles[fit[b]][:, ids].T.astype(float)
        z = rows(v - v.mean(1, keepdims=True))
        K = z @ z[: len(a)].T
        weights = np.linalg.solve(K[: len(a)] + 3 * np.eye(len(a)), K[len(a) :].T).T
        profile[:, a] += weights / len(blocks)
    result = {"profile": profile - profile.mean(1, keepdims=True)}
    for name, k in gram.items():
        x = k[np.ix_(fit, fit)]
        y = k[np.ix_(query, fit)]
        for reg in [0.3, 3.0, 10.0]:
            op = np.linalg.solve(x + reg * np.eye(m), y.T).T
            result[f"{name}_{reg:g}"] = op - op.mean(1, keepdims=True)
    return list(result), np.stack(list(result.values()))


def moments(pred, residual, basis, sections):
    """Blockwise quadratic loss sufficient statistics, normalized to no adjustment."""
    n = pred.shape[0]
    x = pred.reshape(n, -1, pred.shape[-1])
    v = residual.reshape(-1, basis.shape[0])
    result = []
    for s in sections:
        q = basis[s]
        y = v[:, s].astype(float)
        den = np.square(y).sum().clip(1.0e-12)
        a = (x @ (q.T @ q)).reshape(n, -1) @ x.reshape(n, -1).T / den
        b = x.reshape(n, -1) @ (y @ q).ravel() / den
        result.append(np.column_stack([a, b]))
    return np.stack(result)


def fit_weights(m, keep=None, penalty=0.01):
    if keep is None:
        keep = np.arange(len(m))
    i = np.asarray(keep)
    a = m[np.ix_(i, i)] + penalty * np.eye(len(i))
    b = m[i, -1]

    def objective(x):
        y = a @ x
        return x @ (y - 2 * b), 2 * (y - b)

    opt = minimize(
        objective,
        np.zeros(len(i)),
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * len(i),
        constraints=[
            dict(type="ineq", fun=lambda x: 1 - x.sum(), jac=lambda x: -np.ones_like(x))
        ],
        options={"maxiter": 500, "ftol": 1.0e-11},
    )
    if not opt.success or opt.x.min() < -1.0e-7 or opt.x.sum() > 1 + 1.0e-7:
        raise ArithmeticError(opt.message)
    w = np.zeros(len(m))
    w[keep] = opt.x
    return w


def objective(m, w):
    return 1.0 + w @ m[:, :-1] @ w - 2.0 * w @ m[:, -1]
