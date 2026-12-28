"""Calibrate the unknown population fluctuation operator using paired differences."""

import json

import numpy as np

from src.cli.scp_fm.exp_184 import load, panels, profiles, root
from src.cli.scp_fm.exp_184 import out as original
from src.nn.scp_fm.alternate import cov_est
from src.nn.scp_fm.condition_weights import unprojected
from src.nn.scp_fm.fluctuations import Block, blocks, rules, training_pairs
from src.nn.scp_fm.phi import matrix_path

out = root.parent / "exp_199"


def squared(x, y):
    return ((x * x).sum(1)[:, None] + (y * y).sum(1) - 2 * x @ y.T).clip(0)


def norm2(x):
    return np.square(x).sum()


def scores(x, y, groups):
    xx = squared(x, x)
    xy = squared(x, y)
    yy = squared(y, y)
    same = groups[:, None] == groups[None, :]
    expected = np.sqrt(yy[~same]).mean()
    energy = (
        2 * np.sqrt(xy).mean() - np.sqrt(xx[~np.eye(len(x), dtype=bool)]).mean()
    ) / max(expected, 1.0e-12)
    a = (x * x).mean(0)
    b = (y * y).mean(0)
    # The two Gram matrices avoid materializing a 4320 x 4320 covariance block.
    s = norm2(y @ y.T) / len(y) ** 2
    cov = norm2(x @ x.T) / len(x) ** 2 - 2 * norm2(x @ y.T) / (len(x) * len(y)) + s
    return np.r_[
        energy,
        a.sum() / b.sum().clip(1.0e-14),
        norm2(a - b) / max(norm2(b), 1.0e-14),
        cov / max(s, 1.0e-14),
    ]


def oldspace(x, y, fit, values, center):
    n = min(len(values) - 1, 64)
    direct = center / np.linalg.norm(center).clip(1.0e-12)
    a = values - values.mean(0)
    r = a - np.outer(a @ direct, direct)
    u = np.linalg.eigh(r @ r.T)[1][:, -1:-n:-1]
    q = np.linalg.qr(np.column_stack([direct, r.T @ u]), mode="reduced")[0]
    c0, v0 = cov_est(x, q)
    c1, v1 = cov_est(y, q)
    mat = matrix_path(c0, c1, "pooled", 16)[-1]
    tail = matrix_path(np.array([[v0]]), np.array([[v1]]), "pooled", 16)[-1, 0, 0]
    z = fit @ q
    return (z @ mat) @ q.T + tail * (fit - z @ q.T)


def compare(x, y, test, truth, groups, old):
    v = []
    for name in rules():
        op = Block.fit(x, y, name)
        z = op.apply(test)
        exact = op.at(test, op.scale(1, True)[-1])
        more = op.at(test, op.scale(64)[-1])
        err = lambda u: np.sqrt(norm2(u - exact) / max(norm2(exact), 1.0e-12))
        v.append(
            np.r_[
                scores(z, truth, groups),
                err(z),
                err(more),
                min(op.ratio),
                max(op.ratio),
            ]
        )
    v.append(np.r_[scores(old, truth, groups), 0.0, 0.0, 0.0, 0.0])
    return np.stack(v)


def trial(panel):
    m = load("base", original / panel)
    t = dict(np.load(root / panel / "training.npz"))
    f = np.load(profiles / panel / "table_composition.npz")
    a, h = training_pairs(m, t, f)
    basis = unprojected(m, t, f)
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "pairs.npz", controls=a, targets=h)
    ix = blocks(m)
    result = []
    rng = np.random.default_rng(19900)
    for qa, qh in zip(
        np.array_split(rng.permutation(len(a)), 3),
        np.array_split(rng.permutation(len(h)), 3),
        strict=True,
    ):
        ia = np.setdiff1d(np.arange(len(a)), qa)
        ih = np.setdiff1d(np.arange(len(h)), qh)
        x = a[ia]
        test = a[qa]
        y = h[ih].reshape(-1, m.width)
        truth = h[qh].reshape(-1, m.width)
        groups = np.repeat(qh, h.shape[1])
        center = (
            m.field.mean
            + np.average(basis[ih], axis=0, weights=t["weights"][ih])
            - np.average(basis, axis=0, weights=t["weights"])
        )
        # The shared centering cancels in contrasts. This reference uses the
        # fixed training bias for nonlinear coordinates as in the base model.
        old = oldspace(x, y, test, basis[ih], center)
        result.append(
            np.stack(
                [
                    compare(
                        x[:, k], y[:, k], test[:, k], truth[:, k], groups, old[:, k]
                    )
                    for k in ix.values()
                ]
            )
        )
        print(panel, len(result))
    v = np.stack(result)
    arms = [*rules(), "response_basis"]
    assert np.isfinite(v).all()
    np.savez(d / "cv.npz", keys=list(ix), values=v, arms=arms)
    print(panel, "maximum numerical", v[..., :-1, 4:6].max((0, 1, 2)))
    return list(ix), v


def choose(keys, r):
    t = r[..., :-1, 0].mean((0, 1))
    arms = list(rules())
    best = [arms[j] for j in t.argmin(1)]
    common = arms[t.mean(0).argmin()]
    return dict(
        arms=arms,
        keys=keys,
        score=t.tolist(),
        common=common,
        selected=dict(zip(keys, best, strict=True)),
    )


if __name__ == "__main__":
    keys, trial_values = zip(*[trial(s) for s in ["H1", *panels]], strict=True)
    assert keys[0] == keys[1] == keys[2]
    report = choose(keys[0], np.stack(trial_values))
    (out / "decision.json").write_text(json.dumps(report, indent=2))
    print(report["common"], report["selected"])
