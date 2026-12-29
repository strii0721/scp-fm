"""Pre-specified encoder-only and stability checks for EXP_270.

Inputs are normalized log1p measurements. Only the contrast construction
uses known gene pairs. Neither encoding nor decoding uses condition labels.
"""

import gc
import math
import time

import numpy as np
import torch
from scipy.stats import spearmanr

from src.cli.pop_fm.exp_268 import known, paired_match, pairs
from src.cli.pop_fm.exp_268 import test_pair as two_choices
from src.cli.pop_fm.exp_269 import design, jobs
from src.cli.pop_fm.exp_270 import OUT, cohort, decode_gamma
from src.cli.pop_fm.score_269 import load_model, modes
from src.data.pop_fm.observed import CONFIG as C
from src.data.pop_fm.observed import save_json
from src.evaluation.pop_fm.metrics.pop_w2 import full_w2
from src.nn.pop_fm.gamma.geometry import GeometricMoments


class Encoder:
    def __init__(self, name, method, net=None):
        self.name, self.method, self.net = name, method, net

    def encode(self, x):
        if self.method == "mean":
            return x.mean(axis=0, dtype=np.float64)
        if self.method == "gamma":
            return self.net.flat(self.net.encode(x))
        return self.net.encode(x, self.method).ravel()

    def as_matrix(self, z):
        return z.reshape(len(self.net.anchors), -1)

    @torch.inference_mode()
    def support(self, z):
        if self.method == "gamma":
            y, p, _ = decode_gamma(self.net, z)
        else:
            p, t = self.net.unpack(self.as_matrix(z))
            y = self.net.net.expected(t[p > 0]).numpy()
            p = p[p > 0]
        if not np.isfinite(y).all():
            raise ValueError("non-finite conditional mean")
        return y.astype(float), p

    def draw(self, z, rng):
        if self.method == "gamma":
            y, p = self.support(z)
            return y[np.random.default_rng(rng).choice(len(y), 128, p=p)]
        return self.net.generate(self.as_matrix(z), 128, rng)


def candidates(panel, genes, include_mean):
    if include_mean:
        yield Encoder("mean", "mean")
    yield Encoder("gamma", "gamma", GeometricMoments(len(genes)))
    for seed in C["seeds"]:
        for d, random in jobs():
            model, _ = load_model(panel, d, random, seed, genes)
            for method in modes(d, random, False):
                yield Encoder(
                    design(d, random) + "_" + method + "_" + str(seed), method, model
                )
            del model


def dissimilarities(a, b):
    """Euclidean distances using double precision, including wide gamma codes."""
    assert a.shape == b.shape and a.ndim == 2
    m = np.zeros((len(a), len(b)))
    for i in range(0, a.shape[1], 16384):
        u, v = [np.ascontiguousarray(t[:, i : i + 16384], dtype=float) for t in (a, b)]
        m += (
            np.sum(u * u, axis=1)[:, None]
            + np.sum(v * v, axis=1)[None, :]
            - 2 * u @ v.T
        )
    return np.sqrt(np.maximum(0, m))


def matches(dist):
    def top(m):
        tied = np.isclose(m, m.min(1)[:, None], atol=1e-11, rtol=1e-7)
        return tied / tied.sum(1)[:, None]

    return (top(dist) + top(dist.T).T) * 0.5


def permutation(votes, seed):
    n = len(votes)
    rng = np.random.default_rng(seed)
    p = rng.permuted(np.tile(np.arange(n), (10000, 1)), axis=1)
    observed = np.trace(votes) / n
    null = votes[np.arange(n), p].mean(1)
    pval = (1 + int(np.sum(null >= observed - 1e-12))) / 10001
    return {
        "hit": float(observed),
        "chance": 1 / n,
        "p": pval,
        "corrected": min(1.0, pval * 16),
    }


def w_pairs(data, index):
    rng = np.random.default_rng([27001, index])
    i, j = np.triu_indices(len(data), 1)
    k = rng.choice(len(i), 512, replace=False)
    i, j = i[k], j[k]
    w = np.array(
        [
            full_w2(data[a : a + 1], data[b : b + 1])[0]
            for a, b in zip(i, j, strict=True)
        ]
    )
    return i, j, w


def subgeometry(enc, data, i, j, w):
    # Half and full comparisons have different purposes. Keep each separate.
    d = []
    for n in (16, 32, 64):
        a = np.stack([enc.encode(x[:n]) for x in data])
        b = np.stack([enc.encode(x[64 : 64 + n]) for x in data])
        ss = np.array(
            [np.sum((u.astype(float) - v) ** 2) for u, v in zip(a, b, strict=True)]
        )
        d.append(float(ss.mean()))
        if n == 64:
            votes = matches(dissimilarities(a, b))
        del a, b
    a = np.stack([enc.encode(x) for x in data])
    dist = dissimilarities(a, a)[i, j]
    out = {
        "mse": d,
        "rho": float(spearmanr(dist, w).statistic),
        "size": a.shape[1],
        "hit": float(np.trace(votes) / len(a)),
        "distance": dist.tolist(),
        "votes": votes.tolist(),
    }
    return out


def rel(a, b):
    """Change relative to unaltered code or support."""
    return float(
        np.linalg.norm(a.astype(float) - b)
        / max(1e-15, np.linalg.norm(b.astype(float)))
    )


def exact_bias(enc, x):
    """Binomial expectation for the empirical distribution on two cells."""
    ref = enc.encode(x[:2])
    mean = np.zeros(ref.shape, dtype=float)
    for k in range(129):
        p = math.comb(128, k) / 2**128
        sample = np.repeat(x[:2], [k, 128 - k], axis=0)
        mean += p * enc.encode(sample)
    return rel(mean, ref)


def direction(a, seed):
    u = np.random.default_rng(seed).standard_normal(a.shape, dtype=np.float32)
    return u * (np.linalg.norm(a.astype(float)) / np.linalg.norm(u.astype(float)))


def change(a, b):
    """Each perturbed component goes to its closest original conditional mean."""
    y, p = a
    v, q = b
    if not np.isclose(np.sum(q), 1) or not np.isclose(np.sum(p), 1):
        raise ValueError("mass")
    rms2 = float(np.sum(q * np.einsum("ij,ij->i", v, v)))
    # Recompute residuals directly to stabilize small distances.
    dist = np.sum(y * y, axis=1)[:, None] + np.sum(v * v, axis=1)[None, :] - 2 * y @ v.T
    err = y - v[dist.argmin(1)]
    return float(np.sqrt(p @ np.sum(err * err, axis=1) / max(1e-15, rms2)))


def noise_check(enc, x, index, j):
    z = enc.encode(x)
    order = rel(enc.encode(x[::-1].copy()), z)
    duplicate = rel(enc.encode(np.tile(x, (2, 1))), z)
    split = rel(0.5 * (enc.encode(x[:64]) + enc.encode(x[64:])), z)
    dx = direction(x, [27002, index, j, 0])
    dz = direction(z, [27002, index, j, 1])
    out = {"order": order, "copy": duplicate, "halves": split}
    if enc.method != "mean":
        support = enc.support(z)
    for scale in (1, 10):
        step = scale * 0.001
        x1 = np.maximum(x + step * dx, 0).astype("f")
        out["input_" + str(scale)] = rel(x1, x)
        out["encode_" + str(scale)] = rel(enc.encode(x1), z)
        if enc.method == "mean":
            continue
        z1 = (z + step * dz).astype(z.dtype)
        try:
            v = change(enc.support(z1), support)
            if not np.isfinite(v):
                raise ValueError("nonfinite stress value")
            out["decode_" + str(scale)] = v
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            out["decode_" + str(scale)] = None
    return out


def stress(enc, data, index):
    rows = [noise_check(enc, x, index, i) for i, x in enumerate(data)]
    return {"bias": exact_bias(enc, data[0]), "rows": rows}


def synthetic(base, idx, sign):
    """Pool normalized expression before log1p, preserving the measured total."""
    assert base.shape[0] == 32 and sign in (-1, 1)
    c = np.expm1(base.astype(float))
    u = np.array([-1, -1, 1, 1])
    v = np.array([-1, 1, -1, 1])
    x = np.repeat(base[:, None], 4, axis=1)
    for p, s in zip(idx, (u, v, sign * u * v), strict=True):
        w = np.log1p(c[:, p].sum(2))[:, None, :]
        x[:, :, p[:, 0]] = w * (s > 0)[None, :, None]
        x[:, :, p[:, 1]] = w * (s < 0)[None, :, None]
    return x.reshape(128, -1)


def triple_row(enc, x, index, j):
    idx = pairs(x.shape[1], 32, [27003, index, j])
    z = []
    decoded = []
    truth = []
    for k, base in enumerate((x[:32], x[64:96])):
        a = []
        for sign in (1, -1):
            sample = synthetic(base, idx, sign)
            truth.append(float(known(sample, idx, 3)[0] * sign))
            code = enc.encode(sample)
            a.append(code[None])
            if enc.method != "mean":
                # Matched random numbers for the two versions of a background.
                y = enc.draw(code, [27004, index, j, k])
                decoded.append(float(known(y, idx, 3)[0] * sign))
        z.append(np.stack(a))
    if min(truth) <= 0:
        raise ValueError("failed positive control")
    simple = two_choices(*z)[0]
    paired = paired_match(*z)[0]
    if enc.method == "mean":
        assert simple[0] == 0.5 and paired == 0.5
    return {
        "ordinary": float(simple[0]),
        "relative": float(simple[3]),
        "paired": float(paired),
        "truth": truth,
        "signed": decoded,
    }


def checks(panel, action):
    data, genes, meta = cohort(panel)
    index = list(C["datasets"]).index(panel)
    dest = OUT / panel / (action + ".json")
    start = time.perf_counter()
    if action == "geometry":
        i, j, w = w_pairs(data, index)
        meta["pairs"] = [i.tolist(), j.tolist(), w.tolist()]
    assert action in {"stress", "geometry", "triple"}
    results = {}
    for enc in candidates(panel, genes, True):
        if action == "geometry":
            result = subgeometry(enc, data, i, j, w)
        elif action == "stress":
            result = stress(enc, data, index)
        else:
            result = [triple_row(enc, x, index, u) for u, x in enumerate(data)]
        results[enc.name] = result
        print(
            panel, action, enc.name, round(time.perf_counter() - start, 2), flush=True
        )
        gc.collect()
        save_json(dest.with_suffix(".partial.json"), {**meta, "results": results})
    assert len(results) == 20
    dest.with_suffix(".partial.json").replace(dest)
