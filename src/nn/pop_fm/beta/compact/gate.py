"""A shared, label-free convex inverse within a measured gene block."""

from dataclasses import dataclass, replace

import numpy as np

from src.nn.pop_fm.beta.compact.sparse_mean import robust_scale
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from src.nn.pop_fm.beta.allocation.pairs import recover_pairs


def candidates(b, z, base):
    """Yield standardized alternatives before orthogonality and positivity."""
    start = b.extra.shape[1] + b.exact
    m = z.reshape(-1, z.shape[-1])[:, start : b.n_mean].astype(float)
    scale = robust_scale(m)[:, None, :]
    bg = b.standardized(base).reshape(len(m), -1)
    pos = 0
    for lo, hi, w in b.sections:
        if not len(w) or lo == hi:
            continue
        ng = (hi - lo) // 64
        q = m[:, pos : pos + ng * len(w)].reshape(len(m), ng, len(w))
        pos += ng * len(w)
        mu = bg[:, lo:hi].reshape(len(m), ng, 64)
        obs = q @ w
        pair = recover_pairs(q, w, mu)
        smooth = scale * recover_pairs(q / scale, w, mu / scale)
        stack = np.stack((obs, pair, smooth), axis=-1)
        yield lo, hi, stack, features(q, obs, mu, scale, pair, smooth)
    if pos != m.shape[1]:
        raise ValueError("Mismatched block measurement width")


def features(q, obs, mu, scale, pair, smooth):
    """No gene identity, query label, truth or sign of treatment is an input."""
    r = q.shape[-1]
    f = r / 64
    matched = obs / np.sqrt(f)
    ix = np.argmax(abs(matched), axis=-1)

    def top(x):
        return np.take_along_axis(x, ix[..., None], axis=-1)[..., 0]

    def norm(x):
        return np.sqrt(np.sum(x * x, axis=-1))

    t = top(matched)
    base = top(mu).clip(0.1)
    total = norm(q)
    peak = np.sort(abs(matched), axis=-1)[..., -4:]
    spread = scale[..., 0] + np.zeros_like(t)
    support = np.sqrt(np.maximum(total**2 - t * t, 0) / (r - 1))
    prop = t / (base * np.sqrt(f))
    v = np.stack(
        [
            np.full_like(t, f),
            spread,
            total / np.sqrt(r),
            support,
            t,
            base,
            prop,
            peak[..., 3] - peak[..., 2],
            peak[..., 2],
            peak[..., 0],
            abs(t) / spread,
            t / np.maximum(total, 1.0e-7),
            np.mean(mu, -1),
            np.std(mu, axis=-1),
            norm(pair - obs),
            norm(smooth - obs),
            norm(pair - smooth),
            top(pair),
            top(smooth),
            top(pair) / base,
            top(smooth) / base,
            abs(t) / support.clip(0.1),
        ],
        axis=-1,
    )
    return np.arcsinh(v).astype("f")


@dataclass(frozen=True)
class Gate:
    center: np.ndarray
    scale: np.ndarray
    w0: np.ndarray
    b0: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def __call__(self, x):
        def silu(a):
            return a / (1 + np.exp((-a).clip(-70, 70)))

        q = ((x - self.center) / self.scale).clip(-8, 8)
        h = silu(q @ self.w0.T + self.b0)
        r = silu(h @ self.w1.T + self.b1)
        y = (r @ self.w2.T + self.b2).astype(float)
        w = np.exp(y - y.max(-1, keepdims=True))
        return w / w.sum(-1, keepdims=True)

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(**dict(f))


@dataclass(frozen=True)
class Gated(Allocated):
    gate: Gate | None = None

    @classmethod
    def of(cls, b, gate):
        if b.strategy != "pair" or not isinstance(gate, Gate):
            raise ValueError("Expected base pair estimator and a trained gate")
        return cls(
            **{k: getattr(b, k) for k in Allocated.__dataclass_fields__}, gate=gate
        )

    def estimate(self, z, base, correct=True):
        if not correct:
            return super().estimate(z, base, False)
        if self.gate is None:
            raise ValueError("Missing gate")
        n = self.extra.shape[1]
        code = z.reshape(-1, z.shape[-1])
        r = np.zeros((len(code), len(self.order)))
        r[:, : self.exact] = code[:, n : n + self.exact]
        for lo, hi, stack, feat in candidates(self, z, base):
            p = self.gate(feat)
            value = (stack * p[:, :, None, :]).sum(-1)
            r[:, lo:hi] = value.reshape(len(code), -1)
        v = np.empty_like(r)
        v[:, self.order] = r
        return (v[:, : len(self.avg)] * self.noise).reshape(base.shape)

    def save(self, path):
        raise ValueError("Save the underlying model and Gate separately")


def attach(m, gate):
    """Return a model with the same field, measurement and a different inverse."""
    u = m.field.codec
    b = Gated.of(u.model.codec, gate)
    new = replace(u, model=replace(u.model, codec=b))
    return replace(m, field=replace(m.field, codec=new))


def records(b, raw, active):
    """Build per-block loss matrices sufficient for fitting a mixture.

    active is used only to weight losses. The features depend exclusively
    on measured coordinates and training parameters.
    """
    n = len(b.avg)
    x = raw[..., :n].reshape(-1, n)
    z = b.take(raw).reshape(len(x), -1)
    base = b.base_value(z)
    sizes = []
    mask = active.reshape(len(x), -1)
    for lo, hi, choices, features in candidates(b, z, base):
        sel = b.order[lo:hi]
        sd = b.noise[sel].reshape(-1, 64)
        ref = (base[:, sel] - x[:, sel]).reshape(len(x), -1, 64)
        diff = ref[..., None] + choices * sd[None, :, :, None]
        use = mask[:, sel].reshape(len(x), -1, 64)
        d = diff * use[..., None]
        value = np.stack((diff.swapaxes(-1, -2) @ diff, d.swapaxes(-1, -2) @ d), axis=2)
        sizes.append(
            (
                features.reshape(-1, features.shape[-1]),
                value.reshape(-1, 2, 3, 3).astype("f"),
                use.any(-1).reshape(-1),
            )
        )
    return tuple(np.concatenate(a) for a in zip(*sizes, strict=True))
