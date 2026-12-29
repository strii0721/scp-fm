"""Condition weights learned strictly from training contrasts and control cells."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.sc_fm.nu_condition import gram, partitions, rows


def standard(z):
    a = z - z.mean(0, dtype=float)
    return a / a.std(0).clip(1e-7)


def control_bank(x, b):
    f = expression(pad(x))
    good = np.argsort(-f.var(0, dtype=float), kind="stable")[:200]
    state = (f - b.basis.center) @ b.basis.axes[:, :16]
    depth = np.log(x.sum(1, dtype=float))
    features = standard(np.column_stack([state, depth, (f > 0).sum(1)]))
    i, j = np.triu_indices(features.shape[1])
    shape = standard(np.column_stack([features, features[:, i] * features[:, j]]))
    selected = standard(f[:, good])
    bank = []
    for a in range(0, f.shape[1], 512):
        y = standard(f[:, a : a + 512])
        bank.append((y.T @ selected / len(y), y.T @ shape / len(y)))
    return tuple(np.vstack(v) for v in zip(*bank, strict=True))


def channels(x, g, n=None):
    m = x[..., :g].astype(float)
    v = x[..., 2 * g : 3 * g] - m * m
    if n is not None:
        n = np.asarray(n, dtype=float)
        v *= (n / (n - 1))[..., None]
    return np.stack([m, x[..., g : 2 * g], v], axis=-1)


def mask_self(a, landmarks, idx, query):
    """Mean impute the diagonal using only other available references."""
    z = a[landmarks][:, query].astype(float)
    keep = idx[landmarks, None] != query[None, :]
    if not np.all(keep.sum(0)):
        raise ValueError("Too few independent landmarks")
    z = np.where(keep, z, 0.0)
    center = z.sum(0) / keep.sum(0)
    return np.where(keep, z - center, 0.0).T


@dataclass(frozen=True)
class Inputs:
    idx: np.ndarray
    contrast: np.ndarray
    sizes: np.ndarray
    control: np.ndarray
    states: np.ndarray

    def select(self, ids):
        return Inputs(
            self.idx[ids],
            self.contrast[ids],
            self.sizes[ids],
            self.control,
            self.states,
        )

    def __post_init__(self):
        n = len(self.idx)
        if (
            len(np.unique(self.idx)) != n
            or self.contrast.shape != (n, len(self.control), 3)
            or len(self.sizes) != n
            or len(self.states) != len(self.control)
            or np.any(self.sizes <= 1)
        ):
            raise ValueError("Misaligned fit rows")

    def features(self, query, ref):
        parts = [
            mask_self(t, ref, self.idx, query) for t in self.contrast.transpose(2, 0, 1)
        ]
        m, p, v = map(rows, parts)
        w = np.sqrt(np.clip(self.sizes[ref] / np.median(self.sizes), 0.1, 10.0))
        z = rows(parts[0] * w)
        c = rows(self.control[query])
        h = rows(self.states[query])
        # Suppress mean-driven variance and detection, separately per gene.
        r = [rows(x - (x * m).sum(1, keepdims=True) * m) for x in (p, v)]
        return dict(
            profile=m,
            precision=z,
            marginal=np.hstack([m, p, v]),
            shape=np.hstack([m, *r]),
            mixed=np.hstack([c, h, m, p, v]),
            control=c,
            state=h,
            both=np.hstack([c, h]),
            coupled=np.hstack([c, m]),
        )

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(**dict(f))


def grid():
    opt = {"shared": None, "old": ("split", "profile", "linear", 3.0, 0.5)}
    for fit in ("split", "mask"):
        names = ["profile", "precision", "marginal", "shape", "mixed", "coupled"]
        if fit == "mask":
            names += ["control", "state", "both"]
        for name, kind, ridge, level in product(
            names, ["linear", "poly", "rbf"], [0.3, 3.0, 10.0], [0.5, 1.0, 1.5]
        ):
            if (fit, name, kind, ridge, level) == opt["old"]:
                continue
            opt[f"{fit}_{name}_{kind}_{ridge}_{level}"] = (
                fit,
                name,
                kind,
                ridge,
                level,
            )
    return opt


def weights(inp, query, spec):
    """Map training outputs to a zero-sum condition correction around the shared center."""
    n = len(inp.idx)
    query = np.asarray(query)
    if np.intersect1d(inp.idx, query).size:
        raise ValueError("Queries cannot be labeled training conditions")
    coeff = {k: np.zeros((len(query), n)) for k in spec}
    for fit in ("split", "mask"):
        selected = [
            (key, s) for key, s in spec.items() if s is not None and s[0] == fit
        ]
        if not selected:
            continue
        plans = (
            list(partitions(n, "profile"))
            if fit == "split"
            else [(np.arange(n), np.arange(n))]
        )
        for sup, ref in plans:
            if fit == "split" and np.intersect1d(sup, ref).size:
                raise AssertionError("Reference and supervision overlap")
            feats = inp.features(np.r_[inp.idx[sup], query], ref)
            cache = {}
            for key, (_, name, kind, ridge, level) in selected:
                k = name, kind, ridge
                if k not in cache:
                    q = feats[name]
                    a = q[: len(sup)]
                    b = q[len(sup) :]
                    cache[k] = np.linalg.solve(
                        gram(a, a, kind) + np.eye(len(a)) * ridge, gram(a, b, kind)
                    ).T
                coeff[key][:, sup] += cache[k] * (level / len(plans))
    for v in coeff.values():
        v -= v.mean(1, keepdims=True)
        assert np.isfinite(v).all()
    return np.stack(list(coeff.values()))
