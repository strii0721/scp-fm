"""Fixed training-set coordinate scales; no per-query normalization."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FieldScaler:
    """Diagonal change of coordinates. In scaled space use the pullback distance.

    If u = z / s, a velocity, endpoint or coordinate difference is mapped back
    by multiplying by s. Ordinary Euclidean distances generally change.
    """

    offsets: tuple[int, ...]
    scales: tuple[float, ...]

    @staticmethod
    def boundaries(model):
        offsets = list(map(int, model.offsets))
        triangle = offsets[3] - offsets[2]
        triangle //= model.codec.tags + 1
        return tuple(
            offsets[:3]
            + [offsets[2] + i * triangle for i in range(1, 1 + model.codec.tags)]
            + offsets[3:]
        )

    @classmethod
    def fit(cls, model, populations):
        bounds = cls.boundaries(model)
        ss = np.zeros(len(bounds) - 1)
        n = 0
        for x in populations:
            y = model.flat(model.encode(x)).astype(np.float64)
            ss += np.add.reduceat(y * y, bounds[:-1])
            n += 1
        if not n:
            raise ValueError("Expected training populations")
        scales = np.sqrt(ss / (n * np.diff(bounds)))
        if not np.isfinite(scales).all() or np.min(scales) <= 0:
            raise ValueError("Degenerate training fields")
        return cls(bounds, tuple(map(float, scales)))

    def transform(self, z, *, inverse=False):
        if z.shape[-1] != self.offsets[-1] or not np.isfinite(z).all():
            raise ValueError("Invalid endpoint")
        out = np.array(z, dtype=np.result_type(z, np.float32), copy=True)
        for start, stop, scale in zip(
            self.offsets[:-1], self.offsets[1:], self.scales, strict=True
        ):
            out[..., start:stop] *= scale if inverse else 1 / scale
        return out

    def distance(self, u, v):
        return np.linalg.norm(self.transform(u - v, inverse=True), axis=-1)
