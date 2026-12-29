"""Block projections of population residuals. No IDs, target genes or cell-wise side data."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.imputation.state import PopulationCodec


def directions(r, seed, n=64):
    """Deterministic partial Walsh matrix, prefer low column coherence."""
    if not 1 <= r <= n or n & (n - 1):
        raise ValueError("Expected 1..n rows and a power of two")
    h = np.array([[1.0]])
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(128):
        t = h[rng.choice(n, r, replace=False)] / np.sqrt(n)
        score = np.sort(np.abs(t.T @ t - np.eye(n) * (r / n))[0]).tolist()[::-1]
        if best is None or score < best:
            best = score
            matrix = t
    return matrix * rng.choice([-1, 1], n)


def inverse(z, op, correct=True):
    """Invert within each block. The correction lies entirely in the null space."""
    x = z @ op
    if not correct or len(op) == op.shape[-1]:
        return x
    frac = len(op) / op.shape[-1]
    j = np.argmax(abs(x), axis=-1, keepdims=True)
    peak = np.take_along_axis(x, j, axis=-1)
    weight = np.clip((abs(peak) / np.sqrt(frac) - 4) / 2, 0, 1)
    error = np.zeros_like(x)
    np.put_along_axis(error, j, weight * peak / frac, axis=-1)
    return x + error - (error @ op.T) @ op


@dataclass(frozen=True)
class BlockCodec:
    ref: PopulationCodec
    order: np.ndarray
    noise: np.ndarray
    split: int
    upper: np.ndarray
    lower: np.ndarray
    exact: int = 0
    orthogonal: bool = False

    @property
    def width(self):
        return self.depth_index + self.basis.size - 3 * len(self.avg)

    @property
    def n_mean(self):
        return (
            self.exact
            + (self.split - self.exact) // 64 * len(self.upper)
            + (len(self.order) - self.split) // 64 * len(self.lower)
        )

    @property
    def depth_index(self):
        return self.n_mean + self.basis.axes.shape[1]

    @property
    def basis(self):
        return self.ref.basis

    @property
    def avg(self):
        return self.ref.avg

    def predict(self, q, d):
        if self.orthogonal:
            return self.basis.center + q.astype(float) @ self.basis.axes.T
        u = np.concatenate((q, d), axis=-1).astype(float)
        u[..., -1] -= 2 * self.basis.log_depth * u[..., -2]
        return self.avg + ((u - self.ref.mean) / self.ref.sd) @ self.ref.coef

    def project(self, residual):
        u = np.pad(
            residual / self.noise,
            [(0, 0)] * (residual.ndim - 1) + [(0, len(self.order) - len(self.avg))],
        )
        u = u[..., self.order]
        a = [u[..., : self.exact]]
        for mat, op in [
            (u[..., self.exact : self.split], self.upper),
            (u[..., self.split :], self.lower),
        ]:
            v = mat.reshape(*mat.shape[:-1], mat.shape[-1] // 64, 64) @ op.T
            a.append(v.reshape(*u.shape[:-1], -1))
        return np.concatenate(a, axis=-1)

    def residual(self, z, correct=True):
        n = self.exact + (self.split - self.exact) // 64 * len(self.upper)
        pieces = [z[..., : self.exact]]
        for part, op in [
            (z[..., self.exact : n], self.upper),
            (z[..., n : self.n_mean], self.lower),
        ]:
            h = part.reshape(*part.shape[:-1], part.shape[-1] // len(op), len(op))
            val = inverse(h, op, correct)
            pieces.append(val.reshape(*z.shape[:-1], -1))
        r = np.concatenate(pieces, axis=-1)
        out = np.empty_like(r)
        out[..., self.order] = r
        return out[..., : len(self.avg)] * self.noise

    def combine(self, mean, tail):
        # Match the float32 pooled training cache before depth residualization.
        mean, tail = mean.astype("f"), tail.astype("f")
        q = (mean.astype(float) - self.basis.center) @ self.basis.axes
        e = mean - self.predict(q, tail[..., :2])
        return np.concatenate((self.project(e), q, tail), axis=-1).astype("f")

    def take(self, full):
        g = len(self.avg)
        return self.combine(full[..., :g], full[..., 3 * g :])

    def encode(self, counts):
        if counts.ndim != 2 or counts.shape[1] != len(self.avg) or len(counts) < 1:
            raise ValueError("Unexpected population size")
        x = expression(pad(counts))
        p = (x - self.basis.center) @ self.basis.axes
        ld = np.log(counts.sum(1, dtype=float))
        v = np.column_stack((p, ld - self.basis.log_depth))
        raw = v.T @ v / len(v)
        tail = np.r_[ld.mean(), ld @ ld / len(ld), raw[np.triu_indices(len(raw))][:-1]]
        return self.combine(x.mean(0, dtype=float), tail)

    def restore_mean(self, z, correct=True, clip=True):
        if z.shape[-1] != self.width or not np.isfinite(z).all():
            raise ValueError("Invalid endpoint")
        q = z[..., self.n_mean : self.depth_index]
        d = z[..., self.depth_index : self.depth_index + 2]
        m = self.predict(q, d) + self.residual(z, correct)
        return m.clip(0, 9.211) if clip else m

    def lift(self, z, correct=True):
        mean = self.restore_mean(z, correct)
        return self.ref.marginal.expand(
            np.concatenate([mean, z[..., self.depth_index :]], axis=-1)
        )

    def decode(self, z, control, seed=17, sweeps=2, correct=True):
        return self.ref.decoder(control, seed).decode(self.lift(z, correct), sweeps)

    def save(self, path):
        np.savez(path, **{k: v for k, v in vars(self).items() if k != "ref"})

    @classmethod
    def load(cls, path, ref):
        with np.load(path, allow_pickle=False) as f:
            params = dict(f)
        params["split"] = int(params["split"])
        params["exact"] = int(params.get("exact", 0))
        params["orthogonal"] = bool(params.get("orthogonal", False))
        return cls(ref, **params)

    @classmethod
    def fit(
        cls, ref, base, controls, rank, low=4, split=10240, exact=0, orthogonal=False
    ):
        g = len(ref.avg)
        if not 0 < split < g or split % 64:
            raise ValueError("Invalid split")
        if not 0 <= exact < split or exact % 64:
            raise ValueError("Invalid exact block")
        order = np.argsort(-base[:g])
        rng = np.random.default_rng(10701)
        for i in range(0, len(order), 512):
            rng.shuffle(order[i : min(i + 512, split if i < split else g)])
        order = np.r_[order, np.arange(g, 64 * ((g + 63) // 64))]
        temp = cls(
            ref,
            order,
            np.ones(g),
            split,
            directions(rank, 10702),
            directions(low, 10703),
            exact,
            orthogonal,
        )
        m = controls[:, :g].astype(float)
        q = (m - ref.basis.center) @ ref.basis.axes
        est = temp.predict(q, controls[:, 3 * g : 3 * g + 2])
        noise = (m - est).std(0).clip(0.004)
        return cls(ref, order, noise, split, temp.upper, temp.lower, exact, orthogonal)
