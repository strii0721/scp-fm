"""Geometry of ordered composition profiles on training integer groups."""

import json
import os
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from src.cli.scp_fm.exp_211 import out as bank
from src.cli.scp_fm.exp_233 import load, partition, screens, train_seeds
from src.cli.scp_fm.exp_233 import out as parent
from src.nn.pop_fm.beta.compact.ordered import coordinates, inverse, probabilities, styles
from src.nn.scp_fm.composition import expressions

out = parent.parent / "exp_247"


def run(panel):
    bg, x, idx, sizes, genes = partition(panel, "train", True)
    f = np.load(bank / panel / "train.npz")
    np.testing.assert_array_equal(idx, f["idx"])
    m = load("m2816", train_seeds[0], panel)
    p = m.chart.profile

    def obs(v, ids):
        return np.stack([p.values(expressions(v[i], len(genes))) for i in ids])

    a = obs(bg, f["src"][:128])
    b = obs(x, f["ref"][:, :4].reshape(-1, 128))
    v = np.concatenate([a, b])
    raw = np.stack([p.profile(t) for t in v])
    for i in (0, 41, 127):
        np.testing.assert_allclose(raw[i], m.encode(bg[f["src"][i]])[-128:], atol=1e-6)
    y = (np.sort(v, axis=1) - p.offset) / p.scale
    u = np.arange(len(b)) // 4
    i, j = np.triu_indices(len(b), 1)
    inter = u[i] != u[j]

    def pairs(z):
        c = pdist(z[:128])
        d = pdist(z[128:])
        return (c, d[~inter], d[inter])

    targets = pairs(y.reshape(len(y), -1) / np.sqrt(128))
    partner = (np.arange(len(y)) + 133) % len(y)
    sensitivity = np.random.default_rng(24701).normal(size=raw.shape)
    results = []
    for style in styles:
        h = coordinates(raw, style)
        q = inverse(h, style)
        e = abs(raw - q).max()
        assert e < 1e-6
        d = pairs(h)
        s = [spearmanr(t, w).statistic for t, w in zip(targets, d, strict=True)]
        path = []
        for t in [0.25, 0.5, 0.75]:
            rho = inverse((1 - t) * h + t * h[partner], style, project=False)
            probs = probabilities(rho)
            assert np.allclose(probs.sum(-1), 1)
            r = np.stack([p.quantiles(a, 128) for a in rho])
            target = (1 - t) * y + t * y[partner]
            path.append(
                float(np.sqrt(np.mean(((r - p.offset) / p.scale - target) ** 2)))
            )
        # Bring forward perturbations to a common scale using control variability.
        scale = np.sqrt(h[:128].var(0).sum() / h.shape[1])
        moved = inverse(h + sensitivity * scale * 1e-3, style)
        delta = np.linalg.norm(moved - raw, axis=1)
        results.append([*s, *path, e, delta.mean(), delta.max()])
    np.savez(
        out / (panel + ".npz"),
        values=results,
        styles=styles,
        raw=raw,
        profile=v,
        partner=partner,
    )
    print(panel, np.array(results).round(6), flush=True)
    return results


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    with get_context("fork").Pool(int(os.getenv("WORKERS", 2))) as pool:
        v = np.stack(pool.map(run, screens))
    s = np.average(v[:, :, 2], 0, weights=[2, 1, 1])
    chosen = styles[np.argmax(s)]
    print(chosen, s)
    (out / "decision.json").write_text(
        json.dumps(dict(chosen=chosen, scores=dict(zip(styles, s))), indent=2)
    )
