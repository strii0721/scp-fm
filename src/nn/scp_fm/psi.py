"""Same multiscale transport, with a smaller constrained mean representation."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.allocation import Constrained
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.phi import Phi


class CompactFlow(LocalFlow):
    codec_type = Constrained

    @classmethod
    def load(cls, path):
        p = Path(path)
        with np.load(p / "mixture.npz", allow_pickle=False) as f:
            u, v, r = [f[k].item() for k in ["local", "depth", "residual"]]
        from src.nn.pop_fm.beta.local.mixed import DepthLocal

        return cls(
            Phi.load(p, codec_cls=cls.codec_type),
            DepthLocal.load(p / "local.npz"),
            u,
            v,
            r,
        )

    @classmethod
    def refit(cls, parent, train, layout, order, strategy, enforce):
        """Fit a new flow on the same populations, changing only the residual code."""
        c = cls.codec_type.make(
            parent.field.codec.model.codec, layout, order, strategy, enforce
        )
        return cls.with_codec(parent, train, c)

    @classmethod
    def with_codec(cls, parent, train, c):
        f = parent.field
        u = f.codec
        s = u.model
        codec = replace(u, model=replace(s, codec=c))

        def encode(a, v):
            return np.concatenate([s.cross.take(c.take(a)), v], axis=-1)

        x = encode(train["full"], train["high"])
        a = encode(train["controls"], train["hc"])
        idx = s.train["idx"]
        direct = train["full"][np.arange(len(idx)), 0, idx]
        data = (a, x[:, 1:], x[:, 0], direct, train["weights"])
        return cls.fit(
            codec,
            parent.stats,
            data,
            (parent.local_strength, parent.depth_strength),
            parent.residual,
            rank=f.basis.shape[1],
        )


class AllocatedFlow(CompactFlow):
    codec_type = Allocated
