"""Additive population states with training-only imputation of missing marginal fields."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.template import project


def design(x, ld, p=None):
    cols = [np.ones_like(x), x]
    if p is not None:
        cols.append(p)
    return np.stack(cols + [np.broadcast_to(v[:, None], x.shape) for v in ld.T], axis=2)


@dataclass(frozen=True)
class Readout:
    genes: int
    fields: int
    depth: float
    coef: np.ndarray
    scale: np.ndarray

    def take(self, full):
        g = self.genes
        return np.concatenate(
            [full[..., : self.fields * g], full[..., 3 * g :]], axis=-1
        )

    def geometry(self, z):
        x = z.astype(float, copy=True)
        i = self.genes * self.fields
        x[..., i + 1] -= 2 * self.depth * x[..., i]
        return x * self.scale

    def expand(self, z):
        g = self.genes
        if z.shape[-1] != len(self.scale) or not np.isfinite(z).all():
            raise ValueError("Invalid population code")
        x = z.reshape(-1, len(self.scale)).astype(float)
        tail = x[:, self.fields * g :]
        if self.fields == 3:
            return z.copy()
        ld = tail[:, :2].copy()
        ld[:, 1] -= 2 * self.depth * ld[:, 0]
        p = x[:, g : 2 * g] if self.fields == 2 else None
        feat = design(x[:, :g], ld, p)
        pred = np.einsum("ngp,gpk->nkg", feat, self.coef).reshape(len(x), -1)
        values = np.hstack([x[:, : self.fields * g], pred, tail[:, :2]])
        ret = np.hstack([project(values), tail[:, 2:]])
        return ret.reshape(z.shape[:-1] + (ret.shape[-1],)).astype("f")

    @classmethod
    def fit(cls, full, g, fields, penalty=0.002):
        if fields not in [1, 2, 3] or full.ndim != 2 or full.shape[1] <= 3 * g + 2:
            raise ValueError(
                "Expected training groups and a valid marginal specification"
            )
        depth = float(full[:, 3 * g].mean())
        ld = full[:, 3 * g : 3 * g + 2].astype(float, copy=True)
        ld[:, 1] -= 2 * depth * ld[:, 0]
        betas = []
        if fields < 3:
            for j in range(0, g, 384):
                k = min(j + 384, g)
                x = full[:, j:k].astype(float)
                p = full[:, j + g : k + g].astype(float) if fields == 2 else None
                u = design(x, ld, p)
                v = np.stack(
                    [full[:, j + i * g : k + i * g] for i in range(fields, 3)], -1
                ).astype(float)
                m = u.mean(0)
                std = u.std(0).clip(1e-6)
                m[:, 0] = 0
                std[:, 0] = 1
                f = ((u - m) / std).transpose(1, 0, 2)
                lhs = f.transpose(0, 2, 1) @ f
                reg = np.eye(lhs.shape[-1]) * penalty * len(full)
                reg[0, 0] = 0
                beta = (
                    np.linalg.solve(
                        lhs + reg, f.transpose(0, 2, 1) @ v.transpose(1, 0, 2)
                    )
                    / std[:, :, None]
                )
                beta[:, 0] -= np.sum(m[:, :, None] * beta, axis=1)
                betas.append(beta)
        coef = np.concatenate(betas) if betas else np.empty(0)
        # Fix relative weights without using validation or retrieval labels.
        blocks = [full[:, :g]]
        weights = [1.0]
        for i in range(1, fields):
            blocks.append(full[:, i * g : (i + 1) * g])
            weights.append(0.01)
        blocks.extend([ld, full[:, 3 * g + 2 :]])
        weights.extend([0.01, 0.04])
        scale = np.concatenate(
            [
                np.full(
                    y.shape[1],
                    np.sqrt(w / max(np.var(y, axis=0, dtype=float).sum(), 1e-12)),
                )
                for y, w in zip(blocks, weights, strict=True)
            ]
        )
        return cls(g, fields, depth, coef, scale)

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(
                int(f["genes"]),
                int(f["fields"]),
                float(f["depth"]),
                f["coef"],
                f["scale"],
            )
