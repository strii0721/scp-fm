"""One independent vector of noise per output cell, including integer counts.

Fixed integration points calibrate the conditional law. No empirical ranks,
common order statistics or parameter estimates from the generated batch.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from src.nn.pop_fm.iota import project
from src.nn.pop_fm.mu import conserve
from src.nn.pop_fm.omega import sqrt_pair
from src.nn.pop_fm.omega.cell_flow import tensor
from src.nn.pop_fm.omega.cell_scores import condition


def retarget(s0, s1):
    """A PSD map from source covariance to observed covariance on its support."""
    root, inv = sqrt_pair(s0)
    return inv @ sqrt_pair(root @ s1 @ root)[0] @ inv


def law(cov, wa, wb):
    """Scale of two noisy linear scores and their within-gene correlation."""
    va = 1 - np.square(wa).sum(0)
    vb = 1 - np.square(wb).sum(0)
    a = cov @ wa
    b = cov @ wb
    sd0 = np.sqrt(va.clip(0) + (wa * a).sum(0).clip(0))
    sd1 = np.sqrt(vb.clip(0) + (wb * b).sum(0).clip(0))
    rho = ((a * wb).sum(0) / (sd0 * sd1).clip(1e-9)).clip(-0.999, 0.999)
    return np.sqrt(va.clip(0)), np.sqrt(vb.clip(0)), sd0, sd1, rho


def truncation(p, rho):
    """Normal approximation for the positive score given the detection event."""
    t = -ndtri(p.clip(1e-10, 1 - 1e-10))
    ratio = np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi) / p.clip(1e-10)
    mean = rho * ratio
    sd = np.sqrt((1 + rho**2 * ratio * (t - ratio)).clip(0.001))
    return t, mean, sd


def quantile_table(table):
    a = table.astype(np.float32)
    y = a - a.mean(0)
    sd = y.std(0)
    missing = sd < 1e-6
    v = np.linspace(-1.0, 1.0, len(table))
    y[:, missing] = (v / v.std())[:, None]
    y[:, ~missing] /= sd[~missing]
    return y


def draw_noise(n, g, seed):
    if n < 1 or g < 1:
        raise ValueError("Need positive batch and gene counts")
    return tuple(
        np.random.default_rng([25003, int(seed), j]).standard_normal((n, k), dtype="f")
        for j, k in enumerate((50, g, g))
    )


@dataclass
class Distribution:
    """Conditional parameters shared across iid row draws at a fixed endpoint."""

    m: object
    net: object
    z: np.ndarray
    use_flow: bool
    mean: np.ndarray
    source_center: np.ndarray
    op: np.ndarray
    score_cov: np.ndarray
    full: np.ndarray

    @classmethod
    def of(cls, m, net, z, *, use_flow=True, align=True, nodes=384):
        if (
            nodes < 128
            or nodes % 2
            or net.mode != "conditional"
            or z.shape != (m.width,)
        ):
            raise ValueError(
                "Expected a matched conditional score flow and even quadrature size"
            )
        h, a, b0 = condition(m, z)
        full = m.targets(z)[0]
        q, c = m.codec.basis.moments(full)
        w = np.r_[0, 2:50]
        goal = a.astype(float)
        goal[2:] = q
        b = b0.astype(float)
        b[w] = np.sqrt(np.roll(np.diag(c), 1).clip(0))
        if use_flow:
            u = np.random.default_rng(25000).standard_normal(
                (1, nodes // 2, 50), dtype="f"
            )
            r = (
                net.sample(
                    tensor(np.concatenate([u, -u], 1)),
                    tensor(h[None]),
                    tensor(a[None]),
                    tensor(b0[None]),
                )[0]
                .numpy()
                .astype(float)
            )
            mu = r.mean(0)
            cov = np.cov(r.T, ddof=0)
        else:
            mu = net.factors.center.astype(float)
            s = np.linalg.inv(net.factors.matrix.astype(float))
            cov = s.T @ s
        op = np.diag(b / np.sqrt(np.diag(cov).clip(1e-12)))
        if align:
            scale = net.scale.numpy()[w].astype(float).clip(1e-7)
            t = np.outer(scale, scale)
            target = np.roll(c, (1, 1), axis=(0, 1))
            op[np.ix_(w, w)] = (
                retarget(cov[np.ix_(w, w)] / t, target / t)
                * scale[None, :]
                / scale[:, None]
            )
        r = op @ net.factors.matrix
        score = r.T @ cov @ r
        if align:
            np.testing.assert_allclose(
                (op.T @ cov @ op)[np.ix_(w, w)], target, atol=2e-5
            )
        return cls(m, net, z, use_flow, goal, mu, op, score, full)

    def states(self, noise):
        if self.use_flow:
            h, a, b = condition(self.m, self.z)
            x = self.net.sample(
                tensor(noise[None]), tensor(h[None]), tensor(a[None]), tensor(b[None])
            )[0].numpy()
        else:
            x = self.net.factors.inverse(noise)
        return self.mean + (x - self.source_center) @ self.op

    def counts(self, noise, table):
        primary, eps, eta = noise
        n, g = eps.shape
        if (
            eta.shape != (n, g)
            or primary.shape != (n, 50)
            or g != len(self.m.genes)
            or table.shape != self.m.field.codec.readout.table.shape
        ):
            raise ValueError("Incompatible cell-noise dimensions")
        s = self.states(primary)
        depth = np.rint(np.exp(s[:, 0].clip(1.0, 15.0))).astype(np.int64)
        h = ((s - self.mean) @ self.net.factors.matrix).astype("f")
        r = self.m.field.codec.readout
        f = project(self.full[: 3 * g + 2])
        mu, p, m2 = np.split(f[:-2], 3)
        a, b, sa, sb, rho = law(self.score_cov, r.presence, r.positive)
        threshold, center, sd = truncation(p, rho)
        pos = mu / p.clip(1e-10)
        variation = np.sqrt((m2 / p.clip(1e-10) - pos**2).clip(0))
        hit = (h @ r.presence + eps * a) > (threshold * sa)
        hit[:, p <= 0] = False
        hit[:, p >= 1] = True
        # Empty supports would be incompatible with a positive library.
        hit[~hit.any(1), int(mu.argmax())] = True
        rows, cols = np.nonzero(hit)
        y = (h @ r.positive + eta * b)[rows, cols] / sb[cols]
        prob = ndtr((y - center[cols]) / sd[cols])
        index = np.minimum((prob * len(table)).astype(int), len(table) - 1)
        value = pos[cols] + variation[cols] * table[index, cols]
        rate = np.expm1(value.clip(0, 9.211)) * depth[rows] / 10000.0
        raw = np.zeros((n, g), dtype=np.int32)
        raw[rows, cols] = np.maximum(1, np.rint(rate)).astype(np.int32)
        return conserve(raw, depth)
