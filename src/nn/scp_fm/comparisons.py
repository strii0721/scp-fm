"""Count readouts for full and projected means and one-row nonlinear means.

The external shape predictor is learned separately for each representation.
Only its predicted velocity state is passed to the readout, never source
expression, intervention identity or a reference population.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.nn.pop_fm.beta.local.mixed import attenuate
from src.nn.pop_fm.beta.local.readout import standard
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from src.nn.scp_fm.chi import feasible
from src.nn.scp_fm.phi import Phi
from src.nn.scp_fm.population import Chart


def pair_inverse(m, enforce=True, strategy="pair"):
    u = m.field.codec
    c = replace(u.model.codec, strategy=strategy, enforce=enforce)
    return replace(
        m, field=replace(m.field, codec=replace(u, model=replace(u.model, codec=c)))
    )


def frequencies(counts, basis, seed=14301):
    """Frequency directions shared by the short and long RFF comparisons."""
    x = np.column_stack(
        [basis.projected(pad(counts)), np.log(counts.sum(1, dtype=float))]
    )
    sd = x.std(0).clip(1.0e-5)
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(49, 426)) * np.resize(np.asarray([0.45, 0.8, 1.4, 2.0]), 426)
    return z / (np.sqrt(49) * sd[:, None])


def waves(x, ld, basis, w):
    scores = (x - basis.center) @ basis.axes
    phase = np.column_stack([scores, ld - basis.log_depth]) @ w
    return (
        np.stack([np.cos(phase), np.sin(phase)], axis=-1)
        .reshape(len(x), -1)
        .astype("f")
    )


def phase_shift(z, offset, w, inverse=False):
    """Rotate a raw characteristic function by the encoded PC mean."""
    q = z[..., offset - 48 : offset].astype(float)
    y = z[..., offset:].astype(float)
    phase = q @ w[:48]
    sn = np.sin(phase) * (1 if inverse else -1)
    cs = np.cos(phase)
    a, b = y[..., 0::2], y[..., 1::2]
    v = np.stack([a * cs - b * sn, a * sn + b * cs], axis=-1).reshape(y.shape)
    return np.concatenate([z[..., :offset], v], -1)


@dataclass
class Features:
    kind: str
    block: Allocated
    w: np.ndarray
    reference: object

    @property
    def offset(self):
        return len(self.block.avg) if self.kind == "full" else self.block.depth_index

    @property
    def width(self):
        return self.offset + 2 * self.w.shape[1]

    @property
    def j(self):
        return self.offset - 1

    @property
    def genes(self):
        return self.reference.genes

    @property
    def model(self):
        b = self.reference.field.codec.model
        return SimpleNamespace(
            genes=b.genes, train=b.train, beta=b.beta, baseline=b.baseline, chart=self
        )

    @property
    def hist(self):
        return SimpleNamespace(width=0)

    def _check(self, z):
        if z.shape != (self.width,) or not np.isfinite(z).all():
            raise ValueError("Expected a single finite comparator state")

    def directions(self, idx):
        if self.kind == "full":
            y = np.zeros((len(idx), self.width))
            y[np.arange(len(idx)), idx] = 1
            return y
        v = Chart(self.block).directions(idx)[:, : self.offset]
        return np.pad(v, ((0, 0), (0, self.width - self.offset)))

    def from_mean(self, mu, tail=None):
        if self.kind == "full":
            return mu.astype("f")
        b = self.block
        v = b.combine(mu, np.zeros((*mu.shape[:-1], b.width - b.depth_index), "f"))[
            ..., : b.depth_index
        ]
        if self.width == self.offset:
            return v
        if tail is None:
            raise ValueError("Missing harmonic features")
        return np.concatenate(
            [v, tail[..., : self.width - self.offset]], axis=-1
        ).astype("f")

    def encode(self, x):
        a = expression(pad(x))
        tail = None
        if self.width > self.offset:
            tail = waves(
                a, np.log(x.sum(1, dtype=float)), self.block.basis, self.w
            ).mean(0, dtype=float)
        return self.from_mean(a.mean(0, dtype=float), tail)

    def read_mean(self, x):
        if self.kind == "full":
            return x[: self.offset].clip(0, 9.211)
        return self.block.restore_mean(
            np.pad(x[: self.offset], (0, self.block.width - self.offset))
        )

    def transform(self, x):
        return (
            phase_shift(x, self.offset, self.w)
            if self.width > self.offset
            else x.astype(float, copy=True)
        )

    def calibrate(self, a, draws, scaling):
        if scaling != "fixed":
            raise ValueError("Use fixed scales")
        scale = np.ones(self.width)
        if self.kind == "full":
            bins = [(slice(None), 1.2)]
        else:
            bins = [
                (slice(0, self.block.n_mean), 1.0),
                (slice(self.block.n_mean, self.offset), 0.2),
            ]
        if self.width > self.offset:
            bins.append((slice(self.offset, self.width), 0.09))
        for sl, k in bins:
            scale[sl] = np.sqrt(k / np.var(a[:, sl], 0, dtype=float).sum().clip(1e-12))
        return scale, None


def regression(x, y):
    """Select regularization by holding out all draws of each training target."""
    n, r = x.shape[:2]
    u = x.reshape(n * r, -1).astype(float)
    t = y.reshape(n * r, -1).astype(float)
    kernel = u @ u.T
    grid = np.array([0.03, 0.3, 3.0, 30.0, 300.0])
    errors = np.zeros((len(grid), 4))
    parts = np.split(np.arange(t.shape[-1]), [1, 596, 628])
    for fold in np.array_split(np.random.default_rng(14302).permutation(n), 5):
        use = np.repeat(np.isin(np.arange(n), fold), r)
        k = kernel[~use][:, ~use]
        h = kernel[use][:, ~use]
        h = h - h.mean(1, keepdims=True) - k.mean(0) + k.mean()
        k = k - k.mean(1, keepdims=True) - k.mean(0) + k.mean()
        eig, v = np.linalg.eigh(k)
        mu = t[~use].mean(0)
        b = v.T @ (t[~use] - mu)
        a = h @ v
        for i, lam in enumerate(grid):
            residual = mu + (a / (eig + lam)) @ b - t[use]
            for j, part in enumerate(parts):
                errors[i, j] += np.sum(residual[:, part] ** 2) / np.sum(
                    (t[~use][:, part] - mu[part]) ** 2
                ).clip(1e-10)
    ridge = grid[np.argmin(errors.mean(1))]
    k = kernel - kernel.mean(1, keepdims=True) - kernel.mean(0) + kernel.mean()
    w = np.linalg.solve(k + ridge * np.eye(len(k)), t - t.mean(0))
    w -= w.mean(0)
    mu = t.mean(0) - kernel.mean(0) @ w
    return (
        mu,
        u.astype("f"),
        w,
        dict(loss=errors.tolist(), grid=grid.tolist(), ridge=float(ridge)),
    )


def readout(m, mean, tail, seed):
    # Embed only the predicted PC location needed by the nonlinear shape chart.
    b = m.field.codec.model.codec
    loc = (mean.astype(float) - b.basis.center) @ b.basis.axes
    u = np.zeros(m.width)
    l = slice(m.chart.start, m.chart.j)
    u[l] = (loc - m.field.center[l]) * m.field.scale[l]
    u[m.chart.j :] = tail
    a = m.from_coordinates(u)
    z = m.chart.cross.expand(a[: m.chart.main])
    btail = z[b.depth_index :]
    full = b.ref.marginal.expand(np.r_[mean, btail]).astype(float)
    full[3 * len(mean) :] = btail
    mu, cov = standard(m.stats, b.basis, full)
    h = attenuate(
        a[-256:],
        m.stats.reference_at(mu, cov, "mixed"),
        m.local_strength,
        m.depth_strength,
    )
    return m.codec.reader(feasible(h, mu, cov), seed).decode(full, 4)


@dataclass
class GlobalFlow:
    velocity: Phi
    bias: np.ndarray
    features: np.ndarray
    coef: np.ndarray

    @property
    def input(self):
        return self.velocity.codec

    @property
    def width(self):
        return self.input.width

    @classmethod
    def fit(cls, encoder, training, harmonics, targets):
        s = encoder.model
        idx = s.train["idx"]
        g = len(s.genes)
        mu = training["full"][..., :g]
        x = encoder.from_mean(mu, harmonics["targets"])
        a = encoder.from_mean(training["controls"][..., :g], harmonics["controls"])
        t = mu[np.arange(len(idx)), 0, idx]
        phi = Phi.fit(
            encoder,
            a,
            x[:, 1:],
            x[:, 0],
            t,
            training["weights"],
            rank=encoder.reference.field.basis.shape[1],
            chart=encoder,
        )
        z = (encoder.transform(x) - phi.center) * phi.scale
        bias, features, coef, report = regression(z, targets)
        return cls(phi, bias, features, coef), report

    def encode(self, counts):
        return self.input.encode(counts)

    def coordinates(self, x):
        return (
            (self.input.transform(x) - self.velocity.center) * self.velocity.scale
        ).astype("f")

    def prepare(self, names):
        return self.velocity.prepare(names)

    def transport(self, z, ctx, method="pooled"):
        return self.velocity.transport(z, ctx, method)

    def decode(self, y, seed):
        self.input._check(y)
        raw = y / self.velocity.scale + self.velocity.center
        mean = self.input.read_mean(raw)
        shape = self.bias + (self.features @ y) @ self.coef
        return readout(self.input.reference, mean, shape, seed)

    def save(self, p):
        path = Path(p)
        path.mkdir(exist_ok=True, parents=True)
        self.input.block.save(path / "allocation.npz")
        f = self.velocity
        np.savez(
            path / "fit.npz",
            kind=self.input.kind,
            omega=self.input.w,
            bias=self.bias,
            features=self.features,
            coef=self.coef,
            **{k: getattr(f, k) for k in f.__dataclass_fields__ if k != "codec"},
        )

    @classmethod
    def load(cls, p, reference):
        path = Path(p)
        b = Allocated.load(
            path / "allocation.npz", reference.field.codec.model.codec.ref
        )
        with np.load(path / "fit.npz", allow_pickle=False) as f:
            d = dict(f)
        enc = Features(str(d.pop("kind")), b, d.pop("omega"), reference)
        bias, features, coef = [d.pop(k) for k in ["bias", "features", "coef"]]
        for k in ("root", "v0", "v1"):
            d[k] = d[k].item()
        return cls(Phi(enc, **d), bias, features, coef)
