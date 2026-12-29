"""Log-Euclidean coordinates for covariance within one sampled population."""

from dataclasses import dataclass

import numpy as np

from src.nn.scp_fm.population import Chart, PopulationFlow


def unpack(x, j, k, ld):
    """Decode a symmetric block in the centered coordinates used by Within."""
    a, b = np.triu_indices(k)
    y = np.empty(x.shape[:-1] + (k, k), dtype=float)
    u = x[..., j + 1] - 2 * ld * x[..., j] + ld**2
    terms = np.concatenate([x[..., j + 2 :], u[..., None]], axis=-1)
    y[..., a, b] = y[..., b, a] = terms
    return y


def install(x, S, j, ld):
    a, b = np.triu_indices(S.shape[-1])
    y = x.astype(float, copy=True)
    y[..., j + 2 :] = S[..., a[:-1], b[:-1]]
    y[..., j + 1] = S[..., -1, -1] + 2 * ld * x[..., j] - ld**2
    return y


def matrix_function(x, inverse=False):
    eig, q = np.linalg.eigh(x)
    if inverse:
        if eig.max() > 35:
            raise ValueError("Log covariance out of range")
        eig = np.exp(eig)
    else:
        eig = np.log(eig.clip(1e-7))
    return (q * eig[..., None, :]) @ q.swapaxes(-1, -2)


class LogChart(Chart):
    def convert(self, z, inverse=False):
        u = z if inverse else super().convert(z)
        k = self.depth_index - len(self.indices) + 1
        a = unpack(u, self.depth_index, k, self.ld)
        v = install(u, matrix_function(a, inverse), self.depth_index, self.ld)
        return super().convert(v, True) if inverse else v

    def take(self, full):
        return self.convert(self.codec.take(full))

    def debias(self, z, w, control):
        j, ld = self.depth_index, self.ld

        def field(x):
            a = x[..., j + 1 :].copy()
            a[..., 0] -= 2 * ld * x[..., j]
            return a

        # Estimate finite-draw bias using training data only, in the nonlinear chart.
        z = z.copy()
        w = w.copy()
        r = field(z)
        z[:, 0, j + 1 :] += (r[:, 1:].mean(1) - r[:, 0]).mean(0)
        w[j + 1 :] += field(control).mean(0) - field(w)
        return z, w


def aligned_lift(codec, z):
    """Retain the transported covariance when a compressed mean only approximately recovers q."""
    full = codec.lift(z).astype(float)
    b = codec.basis
    j = codec.depth_index
    full[..., b.width - 2 : b.width] = z[..., j : j + 2]
    q = z[..., codec.n_mean : j]
    q2 = (full[..., : len(codec.avg)] - b.center) @ b.axes
    d = z[..., j : j + 1] - b.log_depth
    u = np.concatenate([q, d], -1)
    w = np.concatenate([q2, d], -1)
    s, t = np.triu_indices(u.shape[-1])
    delta = w[..., s] * w[..., t] - u[..., s] * u[..., t]
    full[..., b.width :] = z[..., j + 2 :] + delta[..., :-1]
    return full


@dataclass
class LogPopulationFlow(PopulationFlow):
    @property
    def chart(self):
        return LogChart(self.codec)
