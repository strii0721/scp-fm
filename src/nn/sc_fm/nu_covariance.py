"""An invertible change of population variables and calibrated affine velocities."""

from dataclasses import replace

import numpy as np

from src.nn.pop_fm.beta.cross_moments.flow import centered_flow


class Within:
    def __init__(self, codec):
        self.codec = codec
        self.indices = codec.indices
        self.depth_index = codec.depth_index
        self.avg = codec.avg
        self.ld = codec.basis.log_depth

    def convert(self, z, inverse=False):
        """Work only with a population vector. Reconstruct uncentered moments when leaving."""
        a = z.astype(float, copy=True)
        j = self.depth_index
        q = a[..., len(self.indices) : j]
        d = a[..., j] - self.ld
        v = np.concatenate((q, d[..., None]), -1)
        m, n = np.triu_indices(v.shape[-1])
        sign = 1 if inverse else -1
        a[..., j + 2 :] += sign * v[..., m[:-1]] * v[..., n[:-1]]
        # Preserve the affine depth parameter used to normalize the second depth moment.
        a[..., j + 1] += sign * d**2
        return a

    def finite(self, x):
        out = x.copy()
        j = self.depth_index
        out[..., j + 2 :] *= 127 / 128
        out[..., j + 1] -= (
            out[..., j + 1] - 2 * self.ld * out[..., j] + self.ld**2
        ) / 128
        return out

    def take(self, full):
        """Training API: vector = pool, matrix = draws, 3D = pool followed by draws."""
        x = self.convert(self.codec.take(full))
        if full.ndim == 1:
            return self.finite(x)
        if full.ndim == 3:
            x[:, 0] = self.finite(x[:, 0])
        return x


def robust_weights(means, iterations=60):
    x = np.mean(means, axis=0)
    for _ in range(iterations):
        dist = np.linalg.norm(means - x, axis=-1)
        w = 1 / dist.clip(1e-6)
        w /= w.sum()
        x = w @ means
    return w


def adjust(flow, location, alpha):
    if not 0 < alpha <= 1:
        raise ValueError("Positive endpoint scale up to one required")
    m = centered_flow(flow.c0, flow.c1 * alpha**2, 16)
    r = centered_flow(np.array([[flow.v0]]), np.array([[flow.v1 * alpha**2]]), 16)
    return replace(flow, mean=location, coupling=m, tail=float(r[0, 0]))
