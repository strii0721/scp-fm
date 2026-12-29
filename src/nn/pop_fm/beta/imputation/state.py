"""Small additive count-population signature. The decoder cannot see the source sample."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.cross_moments import Basis
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.imputation import Readout
from src.nn.pop_fm.beta.imputation.integers import ConstrainedDecoder


@dataclass(frozen=True)
class PopulationCodec:
    basis: Basis
    marginal: Readout
    indices: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    avg: np.ndarray
    coef: np.ndarray

    @property
    def width(self):
        return (
            len(self.indices)
            + self.basis.axes.shape[1]
            + self.basis.size
            - 3 * len(self.avg)
        )

    @property
    def depth_index(self):
        return len(self.indices) + self.basis.axes.shape[1]

    def take(self, full):
        n = len(self.avg)
        mean = full[..., :n]
        q = (mean - self.basis.center) @ self.basis.axes
        return np.concatenate(
            [mean[..., self.indices], q, full[..., 3 * n :]], axis=-1
        ).astype("f")

    def encode(self, counts):
        if counts.ndim != 2 or counts.shape[1] != len(self.avg) or len(counts) < 1:
            raise ValueError(
                "Expected a nonempty count population aligned to the gene panel"
            )
        # No density estimate, gene identity input or direct count residual.
        x = expression(pad(counts))
        p = (x - self.basis.center) @ self.basis.axes
        ld = np.log(counts.sum(1, dtype=float))
        v = np.column_stack((p, ld - self.basis.log_depth))
        raw = v.T @ v / len(v)
        cross = raw[np.triu_indices(len(raw))][:-1]
        return np.r_[
            x.mean(0, dtype=float)[self.indices],
            p.mean(0, dtype=float),
            ld.mean(),
            ld @ ld / len(ld),
            cross,
        ].astype("f")

    def restore_mean(self, z):
        if z.shape[-1] != self.width or not np.isfinite(z).all():
            raise ValueError("Invalid population state")
        k = len(self.indices)
        u = z[..., k : self.depth_index + 2].astype(float, copy=True)
        u[..., -1] -= 2 * self.basis.log_depth * u[..., -2]
        pred = self.avg + ((u - self.mean) / self.sd) @ self.coef
        pred[..., self.indices] = z[..., :k]
        return pred.clip(0, 9.211)

    def lift(self, z, known=None):
        pred = self.restore_mean(z)
        if known is not None:
            j, value = known
            if not (0 <= j < len(self.avg)) or value < 0 or not np.isfinite(value):
                raise ValueError("Invalid direct-effect prior")
            pred[..., j] = value
        return self.marginal.expand(
            np.concatenate([pred, z[..., self.depth_index :]], -1)
        )

    def decoder(self, control, seed):
        return ConstrainedDecoder(self.basis, control, seed)

    def decode(self, z, control, seed=17, sweeps=2, known=None):
        return self.decoder(control, seed).decode(self.lift(z, known), sweeps)

    def save(self, path):
        fields = {k: v for k, v in vars(self).items() if k not in ["basis", "marginal"]}
        for k, v in vars(self.basis).items():
            fields["basis_" + k] = v
        for k, v in vars(self.marginal).items():
            fields["readout_" + k] = v
        np.savez(path, **fields)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            b = Basis(d["basis_center"], d["basis_axes"], float(d["basis_log_depth"]))
            f = Readout(
                int(d["readout_genes"]),
                int(d["readout_fields"]),
                float(d["readout_depth"]),
                d["readout_coef"],
                d["readout_scale"],
            )
            return cls(b, f, *(d[k] for k in ["indices", "mean", "sd", "avg", "coef"]))
