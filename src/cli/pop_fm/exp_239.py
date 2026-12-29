"""Score conditional completions only on training draws at no extra width."""

import numpy as np

from src.cli.scp_fm.exp_233 import load, locations, screens, train_seeds
from src.cli.scp_fm.exp_233 import out as parent
from src.nn.pop_fm.beta.compact.heterogeneity import Dispersion, completion, diag
from src.nn.pop_fm.beta.completion import covariance

out = parent.parent / "exp_239"
rules = ["shared"] + [
    f"{m}_{u}_{g}"
    for m in ["fixed", "fit", "diagonal"]
    for u in ["raw", "cond"]
    for g in [0.25, 0.5, 1, 2]
]


def moments(m, x):
    b = m.field.codec.model.codec
    z = b.take(x).astype(float)
    j = b.depth_index
    q = z[..., b.n_mean : j]
    c = covariance(z, q, j, b.basis.log_depth)
    ix = np.r_[-1, np.arange(48)]
    return z[..., b.n_mean : j + 1][..., ix], c[..., ix, :][..., ix]


def fit(m, train):
    return Dispersion.fit(*moments(m, train["controls"]), m.chart.cross.corr)


def fields(c):
    i, j = np.triu_indices(41, 1)
    a = c[..., 8:, 8:]
    w = np.sqrt(diag(a).clip(1e-9))
    v = a[..., i, j]
    return np.stack([v, v / (w[..., i] * w[..., j])], axis=-2)


def score(panel):
    seed = train_seeds[0]
    m = load("m2816", seed, panel)
    with np.load(locations(seed, panel)["fit"] / "training.npz") as f:
        op = fit(m, f)
        u, c = moments(m, f["full"][:, 1:])
    names = [*rules, "alternate", "oracle_raw", "oracle_cond"]
    actual = fields(c)
    # Same group and another, independently resampled group of the same condition.
    ref = np.stack([actual, np.roll(actual, -1, axis=1)], -3)
    unknown = np.array(np.triu_indices(41, 1)) + 8
    a = c.copy()
    a[..., unknown[0], unknown[1]] = np.nan
    a[..., unknown[1], unknown[0]] = np.nan
    values = []
    mind = 1e9
    err = 0

    def evaluate(y):
        nonlocal mind, err
        np.testing.assert_array_equal(y[..., :8, :], c[..., :8, :])
        err = max(err, float(abs(diag(c) - diag(y)).max()))
        mind = min(mind, float(np.linalg.eigvalsh(y).min()))
        val = ((fields(y)[..., None, :, :] - ref) ** 2).mean(-1)
        assert np.isfinite(val).all()
        return val

    for name in rules:
        y = op.restore(u, a, name)
        if name == "shared":
            r = m.chart.cross.rotation
            np.testing.assert_allclose(
                y, r.T @ m.chart.cross.approximate(r @ c @ r.T) @ r, atol=5e-6
            )
        values.append(evaluate(y))
    alt = op.loadings(u, a, "fit_raw_1")
    alt[..., ::2] *= -1
    values.append(evaluate(completion(a, op.corr, alt)))
    raw, cond, s = op.shifts(u, a)
    for direction in [raw, cond]:
        # Inaccessible to the reader. Select a scalar for each group with
        # its actual missing covariance, then score both it and a second draw.
        best = values[0]
        for level in 2.0 ** np.arange(-5, 4):
            v = (direction * np.sqrt(level) / s.clip(1e-7)).clip(-0.999, 0.999)
            res = evaluate(completion(a, op.corr, v))
            best = np.where(
                (res[..., 0, 0] < best[..., 0, 0])[..., None, None], res, best
            )
        values.append(best)
    assert mind >= -1e-5 and err < 1e-5
    v = np.stack(values, 2)
    np.savez(out / (panel + ".npz"), values=v, keys=names, min_eig=mind, max_err=err)
    e = v.mean((0, 1))
    print(panel, v.shape, mind, err, flush=True)
    return e / e[0]


if __name__ == "__main__":
    out.mkdir(exist_ok=True, parents=True)
    r = np.stack([score(panel) for panel in screens])
    for j, k in enumerate([*rules, "alternate", "oracle_raw", "oracle_cond"]):
        print(
            k,
            r[:, j, 0, 0].round(5),
            np.average(r[:, j], 0, [2, 1, 1]).ravel().round(5),
        )
    print(
        "selected", rules[np.argmin(np.average(r[:, : len(rules), 0, 0], 0, [2, 1, 1]))]
    )
