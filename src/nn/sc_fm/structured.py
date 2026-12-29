"""Train residual velocities around a closed-form time-dependent population flow."""

import math

import numpy as np
import torch
from torch import nn

from src.nn.sc_fm.exact import Exact
from src.nn.sc_fm.joint import tensor


def rate(t, h, ratio):
    s = ((1 - t).square() + t.square() * ratio).sqrt()
    v = ((1 - t - h).square() + (t + h).square() * ratio).sqrt()
    return (2 * (t * (ratio + 1) - 1) + h * (ratio + 1)) / (s * (s + v))


class Structured(nn.Module):
    """Time and span conditioned field in the moving frame, scaled by sqrt(D).

    Each mode has its exact Gaussian instantaneous / average velocity initially.
    A condition-dependent residual changes the 64-dimensional projected velocity
    and a further gate for each feature block acts on every coordinate.
    """

    def __init__(self, exact, lengths, hidden=96):
        super().__init__()
        width, rank = exact.basis.shape
        if sum(lengths) != width or min(lengths) < 1:
            raise ValueError("Expected contiguous blocks covering the state")
        self.lengths = tuple(int(i) for i in lengths)
        self.register_buffer("q", tensor(exact.basis))
        self.register_buffer("p", tensor(exact.forward / math.sqrt(width)))
        self.register_buffer("w", tensor(exact.inverse * math.sqrt(width)))
        self.register_buffer("ratio", tensor(exact.ratio))
        self.register_buffer("tail", tensor(exact.tail))
        self.mlp = nn.Sequential(
            nn.Linear(2 * rank + len(lengths) + 4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, rank + len(lengths)),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    @classmethod
    def of(cls, model):
        return cls(Exact.of(model.field), [len(i) for i in model.chart.sections])

    def forward(self, x, t, h, c):
        v = x @ self.q
        y = v @ self.p
        blocks = torch.split(x, self.lengths, dim=1)
        norm = torch.stack([z.square().mean(1).log1p() for z in blocks], dim=1)
        whitened = y / ((1 - t).square() + t.square() * self.ratio).sqrt()
        features = torch.cat([whitened, c, norm, t, 4 * t * (1 - t), h, h * t], dim=1)
        r, gate = self.mlp(features).split([len(self.ratio), len(blocks)], dim=1)
        adjust = torch.cat(
            [z * gate[:, i : i + 1] for i, z in enumerate(blocks)], dim=1
        )
        off = rate(t, h, self.tail)
        vel = (y * rate(t, h, self.ratio) + r) @ self.w
        return (vel - v * off) @ self.q.T + x * off + adjust

    def integrate(self, x, c, mode="mid", steps=16):
        def field(z, time, width=0.0):
            return self(
                z, z.new_full((len(z), 1), time), z.new_full((len(z), 1), width), c
            )

        if mode in {"one", "tangent"}:
            return x + field(x, 0, 1.0 if mode == "one" else 0.0)
        if steps < 1 or mode not in {"mid", "secant"}:
            raise ValueError("Invalid integration request")
        for i in range(steps):
            if mode == "secant":
                x = x + field(x, i / steps, 1.0 / steps) / steps
            else:
                mid = x + field(x, i / steps) / (2 * steps)
                x = x + field(mid, (i + 0.5) / steps) / steps
        return x

    def save(self, path, scale):
        torch.save(
            {
                "state": self.state_dict(),
                "lengths": self.lengths,
                "scale": tensor(scale),
                "hidden": self.mlp[0].out_features,
            },
            path,
        )

    @classmethod
    def load(cls, path):
        a = torch.load(path, weights_only=True, map_location="cpu")
        v = a["state"]
        u = math.sqrt(len(v["q"]))
        exact = Exact(
            v["q"].numpy(),
            v["p"].numpy() * u,
            v["w"].numpy() / u,
            v["ratio"].numpy(),
            float(v["tail"]),
        )
        obj = cls(exact, a["lengths"], a["hidden"])
        obj.load_state_dict(v)
        return obj.eval(), a["scale"].numpy()


class LocalCovariance(nn.Module):
    """Recover weighted local rows before measuring their feature covariance.

    Inputs are coordinates z (before moving frame and sqrt(D) scaling).
    The group frequencies, column zero, are excluded. The reference shape
    subtracted from the stored rows is recomputed differentiably.
    """

    def __init__(self, model):
        super().__init__()
        stats = model.stats
        c = model.chart
        k = c.cross.k
        i, j = np.triu_indices(k)
        pos = np.zeros((k, k), dtype=int)
        pos[i, j] = pos[j, i] = np.arange(len(i))
        self.register_buffer("root", torch.as_tensor(pos[:8] + c.j + 1))
        self.register_buffer(
            "mean", torch.as_tensor(np.r_[c.j, np.arange(c.start, c.start + 7)])
        )
        for key, val in dict(
            center=model.field.center,
            scale=model.field.scale,
            offset=stats.offset,
            sd=stats.scale,
            reference=stats.reference,
            centers=stats.centers,
        ).items():
            self.register_buffer(key, tensor(val))
        core = getattr(c, "core", c)
        self.residual = core.residual
        projection = getattr(core, "projection", None)
        if projection is None:
            if core.width - core.main != 256 or core.width != len(self.center):
                raise ValueError(
                    "Expected full or explicitly projected local statistics"
                )
            self.local = slice(-224, None)
            self.projection = None
        else:
            self.local = slice(core.main + 32, core.width)
            self.register_buffer("projection", tensor(projection.axes.T))
            if projection.axes.shape != (224, core.width - core.main - 32):
                raise ValueError("Incompatible local residual projection")

    def rows(self, z):
        x = z / self.scale + self.center
        r = x[..., self.local]
        if self.projection is not None:
            r = r @ self.projection
        r = r.reshape(*z.shape[:-1], 16, 14)
        if not self.residual:
            return r
        u = (x[..., self.mean] - self.offset) / self.sd
        s = x[..., self.root] / self.sd[:, None]
        v = s.double() @ s.double().mT
        w, q = torch.linalg.eigh(v)
        rot = ((q * w.clamp_min(1.0e-10).sqrt().unsqueeze(-2)) @ q.mT).float()
        a = self.reference @ rot + u.unsqueeze(-2)
        p = (a @ self.centers.T - 0.5 * self.centers.square().sum(1)).softmax(-1)
        b = torch.cat(
            [torch.ones_like(a[..., :1]), a, 0.5 * (a[..., 1:6].square() - 1)], dim=-1
        )
        return r + p.mT @ b / len(self.reference)

    def forward(self, z):
        y = self.rows(z)[..., 1:]
        d = y - y.mean(-2, keepdim=True)
        return d.mT @ d / (d.shape[-2] - 1)
