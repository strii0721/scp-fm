"""Small deterministic regression tests; no real cells or model selection."""

import numpy as np
import torch
from .metrics import cross_inner, ordered_contrast, positive_spans, Features, score
from .stats import pool, classify, positive, negative, merge


def test_spans_and_shuffle():
    x = torch.tensor(
        [[0.0, 4.0, 0.0], [1.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 8.0, 0.0]],
        dtype=torch.double,
    )[None]
    spans = positive_spans(x)
    assert torch.isfinite(spans).all()
    assert torch.allclose(spans[0], x.new_tensor([0.0, 1.7, 0.0, 0.0, 3.8, 0.0]))
    f = Features(torch.arange(3), torch.eye(3), torch.eye(3))
    z = f(x)
    assert z["blank"].item() == 1 / 3
    s, p = score(z, z, z, z, z)
    assert s["E_plus"].item() == 0 and p["S_cov"].item() == 0


def test_ordered_pairs():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(5, 7, dtype=torch.double, generator=g)
    y = torch.randn(5, 7, dtype=torch.double, generator=g)
    j = cross_inner(x, y)
    err = ordered_contrast(x, y)
    for i in range(5):
        for k in range(5):
            assert torch.allclose(j[i, k], (x[i] - x[k]) @ (y[i] - y[k]))
            assert torch.allclose(
                err[i, k], ((x[k] - y[i]).square() - (x[i] - y[i]).square()).mean()
            )
    assert torch.allclose(j, cross_inner(x + 12, y - 9))
    assert torch.allclose((err + err.T) / 2, j / 7)


def test_weights():
    blocks = []
    cases = [("a", ["t1", "t2", "t3"]), ("b", ["t3", "t4"]), ("c", ["t1", "t2", "t4"])]
    for t, (b, targets) in enumerate(cases):
        one = np.stack([np.arange(len(targets)) + t, np.arange(len(targets)) + t + 2])
        pair = one[:, :, None] + 2 * one[:, None, :]
        blocks.append(
            (
                17,
                b,
                targets,
                {"W64": one},
                {"S_mu": pair, "ref_mu": 2 * pair, "S_cov": pair, "ref_cov": 3 * pair},
                "",
            )
        )
    point = pool(blocks)
    assert point["S_mu"] == 3 * point["W64"]
    # Twenty labels ensure distinct pairs for all deterministic draws.
    name = [f"x{i:02}" for i in range(20)]
    values = np.arange(20, dtype=float)
    vv = values[:, None] + values[None, :]
    block = [
        (
            17,
            "full",
            name,
            {"W64": np.stack([values, values])},
            {k: np.stack([vv, vv]) for k in ("S_mu", "ref_mu", "S_cov", "ref_cov")},
            "",
        )
    ]
    boot = pool(blocks + block, ci=True, draws=80)
    gen = np.random.default_rng(12121)
    sw = gen.multinomial(24, np.full(24, 1.0 / 24), size=80)
    ans = []
    for row in sw:
        w = dict(zip(sorted(set(name + ["t1", "t2", "t3", "t4"])), row))
        num = den = 0
        for _, _, t, _, two, _ in blocks + block:
            for i, c in enumerate(t):
                for j, other in enumerate(t):
                    if i == j:
                        continue
                    weight = w[c] * w[other] / (len(t) - 1)
                    den += weight
                    num += weight * two["S_mu"][:, i, j].mean()
        ans.append(num / den)
    assert np.allclose(boot["ci"]["S_mu"], np.quantile(ans, [0.025, 0.975]))


def test_boundary_rules():
    assert positive([0, 0.3]) == "insufficient"
    assert negative([0, 0.3]) == "fail"
    assert merge(["pass", "insufficient"]) == "insufficient"
    assert merge(["fail", "insufficient"]) == "fail"
    p = {"W64": 0, "W128": 0, "J": 0}
    ci = {"J": [0, 0]}
    for k in ["mu", "zero", "plus", "cov"]:
        p.update({"v_" + k: 0, "dXY_" + k: 0, "dGX_" + k: 0})
    ci.update(
        {
            "ref_cov": [-1, 1],
            "ref_mu": [1, 1],
            "lower_mu": [0.0, 0.1],
            "upper_mu": [-0.1, -0.05],
        }
    )
    d = classify({"point": p, "ci": ci})
    assert d["dW"] == "pass" and d["J"] == "fail" and d["E_mu"] == "pass"
    assert d["S_cov"] == "insufficient" and d["S_mu"] == "insufficient"
