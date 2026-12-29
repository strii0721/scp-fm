"""How many observed covariances are needed to retain paired shape information?"""

import json

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.h1 import out as prep
from src.nn.pop_fm.beta.completion import covariance
from src.nn.pop_fm.beta.sparse.covariance import Cross
from src.nn.scp_fm.tau import Tau

out = prep.parent / "exp_122"
ranks = [0, 2, 4, 8, 12, 16, 24, 32, 48]


def diagnose(x, a, b):
    def center(m):
        return m - m.mean(axis=1, keepdims=True)

    A, B, X = map(center, (a, b, x))

    def inner(c, d):
        return (c * d).sum((-1, -2))

    def norm(c):
        return np.sqrt(inner(c, c))

    k = a.shape[1]
    hits = np.stack(
        [
            cdist(u.reshape(k, -1), v.reshape(k, -1)).argmin(1) == np.arange(k)
            for u, v in zip(x, b, strict=True)
        ]
    )
    return np.stack(
        [
            inner(X, B),
            inner(A, B),
            inner(X, A) / (norm(X) * norm(A)).clip(1e-9),
            norm(X) ** 2,
            norm(A) ** 2,
            norm(x - a) ** 2,
            norm(x - b) ** 2,
            hits,
        ],
        axis=-1,
    )


def main():
    out.mkdir(parents=True, exist_ok=True)
    tau = Tau.load(prep.parent / "exp_116/model")
    b = tau.model.codec
    z = b.take(np.load(prep / "train.npz")["z"]).astype(float)
    j = b.depth_index
    S = covariance(z, z[..., b.n_mean : j], j, b.basis.log_depth)
    v = np.load(prep.parent / "exp_114/scores.npz")
    C = v["covariances"].astype(float)
    assert v["sizes"][-1] == 48
    a, c = C[:, :, -1], C[:, :, 0]
    result = {}
    data = []
    regular = np.linalg.eigvalsh(S)[..., 0] > 1e-7
    diagnostics = {}
    for style in ["ordered", "learned"]:
        for k in ranks:
            model = Cross.fit(k, style, S[:, 0], S[:, 1:], b.basis.log_depth)
            key = f"{style}{k}"
            model.save(out / f"{key}.npz")
            h = model.take(z)
            u = model.convert(h)
            mismatch = []
            for check in [model.take(model.expand(h)), model.convert(u, True)]:
                e = np.max(np.abs(check - h), axis=-1)
                np.testing.assert_array_less(e[regular], 1e-7)
                assert np.isfinite(e).all()
                mismatch.append(e)
            diagnostics[key] = np.stack(mismatch)
            x = model.approximate(a)
            if k == 48:
                np.testing.assert_allclose(x, a, atol=1e-5)
            d = diagnose(x, a, c)
            data.append(d)
            s = d.mean((0, 1))
            val = dict(
                width=int(tau.width - 1225 + model.size),
                fields=model.size,
                cross=float(s[0] / s[1]),
                cos=float(s[2]),
                amplitude=float(np.sqrt(s[3] / s[4])),
                mse_a=float(s[5]),
                mse_b=float(s[6]),
                recall=float(s[7]),
            )
            result[key] = val
            print(key, val["fields"], np.round(list(val.values())[2:], 5))
    np.savez(out / "roundtrip.npz", regular=regular, **diagnostics)
    minimum = result["ordered48"]["recall"] - 0.03
    for k, r in result.items():
        r["eligible"] = (
            r["cross"] >= 0.95 and r["cos"] >= 0.90 and r["recall"] >= minimum - 1e-10
        )
    chosen = min(
        (k for k, v in result.items() if v["eligible"]),
        key=lambda k: result[k]["width"],
    )
    print("selected", chosen)
    np.savez(
        out / "scores.npz",
        names=v["names"],
        arms=list(result),
        values=data,
        chosen=chosen,
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
