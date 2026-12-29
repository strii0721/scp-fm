"""Separate an inferred direct effect from cross-fitted indirect condition information."""

from itertools import product

import numpy as np

from src.nn.sc_fm.nu_condition import gram, partitions, rows
from src.nn.sc_fm.nu_covariance import robust_weights


def weighted_median(a, w):
    i = a.argsort()
    return a[i[np.searchsorted(w[i].cumsum(), w.sum() / 2)]]


def fit_direct(x, y):
    x = x.astype(float)
    y = y.astype(float)
    const = (x @ y) / max(x @ x, 1e-10)
    med = weighted_median(y / x.clip(1e-7), x)
    u = np.column_stack((x, x * np.log1p(x)))
    beta = np.array([med, 0.0])
    for _ in range(80):
        w = 1 / np.sqrt((y - u @ beta) ** 2 + 0.002**2)
        beta = np.linalg.solve((u.T * w) @ u + np.eye(2) * 1e-6, (u.T * w) @ y)
    grid = np.linspace(0.001, 0.5, 1000)
    idx = np.abs(np.log1p(np.expm1(x)[:, None] * grid) - y[:, None]).sum(0).argmin()
    return {
        "ls": [float(const)],
        "median": [float(med)],
        "slope": beta.tolist(),
        "raw": [float(grid[idx])],
    }


def retention(x, kind, beta):
    x = x.astype(float)
    if kind in ("ls", "median"):
        value = x * beta[0]
    elif kind == "slope":
        value = x * (beta[0] + beta[1] * np.log1p(x))
    elif kind == "raw":
        value = np.log1p(np.expm1(x) * beta[0])
    else:
        raise ValueError(kind)
    return value.clip(0, x)


def all_models():
    return list(
        product(
            ["control", "profile", "both", "augmented"],
            ["linear", "rbf"],
            [0.3, 3.0, 10.0],
            [0.25, 0.5, 1.0],
            [False, True],
        )
    )


def features(d, query, anchors, style):
    fields = []
    if style != "profile":
        fields.append(rows(d["control"][query]))
    if style != "control":
        p = d["profiles"][anchors][:, query].T.astype(float)
        fields.append(rows(p - p.mean(1, keepdims=True)))
    if style == "augmented":
        a = d["control"][query, -5:-1].astype(float)
        fields.append(rows(np.column_stack([a, np.ones(len(a))])))
    return np.hstack(fields)


def weights(d, q, train, query, models):
    """Each component sums to zero so only treatment contrasts are transferred."""
    ix = d["idx"]
    result = np.zeros((len(models), len(query), len(ix)))
    for style in sorted(set(v[0] for v in models)):
        ids = [i for i, v in enumerate(models) if v[0] == style]
        blocks = list(partitions(len(train), style))
        for a, b in blocks:
            sup, anchors = train[a], train[b]
            assert not np.intersect1d(sup, anchors).size
            r = robust_weights(q[sup])
            f = features(d, np.r_[ix[sup], query], anchors, style)
            for kind in sorted(set(models[i][1] for i in ids)):
                K = gram(f, f[: len(a)], kind)
                cache = {}
                for i in ids:
                    _, kernel, ridge, factor, weighted = models[i]
                    if kernel != kind:
                        continue
                    key = (ridge, weighted)
                    if key not in cache:
                        w = r if weighted else np.full_like(r, 1 / len(r))
                        op = K[: len(a)] + np.diag(ridge / (w * len(w)))
                        v = np.linalg.solve(op, K[len(a) :].T).T
                        cache[key] = v - v.sum(1, keepdims=True) * w
                    result[i][:, sup] += cache[key] * (factor / len(blocks))
    return result


def select(d, q, mean, cov, base, observed):
    idx = d["idx"]
    n = len(idx)
    models = all_models()
    scores = []
    direct = []
    gram_matrices = []
    for a in [mean, q, cov]:
        v = a - a.mean(0)
        gram_matrices.append(v @ v.T)
    for seed in [11701, 11702, 11703]:
        losses = []
        outcomes = []
        for test in np.array_split(np.random.default_rng(seed).permutation(n), 5):
            train = np.setdiff1d(np.arange(n), test)
            z = weights(d, q, train, idx[test], models)
            assert not np.any(z[:, :, test])
            z = np.concatenate([np.zeros_like(z[:1]), z])
            z[:, :, train] += robust_weights(q[train])
            z[:, np.arange(len(test)), test] -= 1
            group = []
            for G in gram_matrices:
                v = z.reshape(-1, n)
                error = np.sqrt(np.maximum((v @ G * v).sum(1), 0)).reshape(z.shape[:2])
                group.append(error.mean(1) / error[0].mean())
            losses.append(np.stack(group, 1))
            fits = fit_direct(base[train], observed[train])
            outcomes.append(
                np.array(
                    [
                        np.abs(retention(base[test], k, b) - observed[test]).mean()
                        for k, b in fits.items()
                    ]
                )
            )
        scores.append(np.mean(losses, 0))
        direct.append(np.mean(outcomes, 0))
    values = np.mean(scores, axis=0).mean(1)
    choices = [None] + models
    best = int(values.argmin())
    controls = min(
        (i for i, v in enumerate(choices) if v and v[0] == "control"),
        key=lambda i: values[i],
    )
    name = list(fits)[np.mean(direct, 0).argmin()]
    fit = fit_direct(base, observed)
    return (
        dict(
            selected=choices[best],
            control=choices[controls],
            score=float(values[best]),
            control_score=float(values[controls]),
            direct=name,
            fits=fit,
            direct_cv=dict(zip(fits, np.mean(direct, 0).tolist(), strict=True)),
        ),
        np.array(scores),
        np.array(direct),
    )


def condition_predictions(tau, names, query, q, choice, which="selected"):
    model = tau.model
    f = model.flow
    cfg = choice[which]
    n = len(model.train["idx"])
    if cfg is None:
        coef = np.zeros((len(query), n))
    else:
        coef = weights(model.train, q, np.arange(n), query, [cfg])[0]
    cx = (coef @ model.train["y"]) @ f.basis.T
    hx = coef @ tau.shape.response
    x = model.baseline[query]
    method = choice["direct"]
    value = retention(x, method, choice["fits"][method])
    direct = model.chart.directions(query) * ((value - x)[:, None] * f.scale)
    return cx, direct, hx
