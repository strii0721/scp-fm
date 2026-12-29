"""Anonymous count decoder and conditional population flow, NumPy inference."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.copula.hurdle import Hurdle
from src.nn.scp_fm.population import PopulationFlow, shrink


@dataclass
class CountFlow:
    model: PopulationFlow
    readout: Hurdle

    def save(self, path):
        path = Path(path)
        self.model.save(path)
        self.readout.save(path / "hurdle.npz")

    @classmethod
    def load(cls, path):
        return cls(PopulationFlow.load(path), Hurdle.load(Path(path) / "hurdle.npz"))

    def encode(self, counts):
        return self.model.codec.encode(counts)

    def transport(self, source_state, target, method="flow"):
        if (
            source_state.shape != (self.model.codec.width,)
            or not np.isfinite(source_state).all()
        ):
            raise ValueError("Invalid source population vector")
        c, d = self.model.prepare([target])
        op = self.model.flow
        if method == "pooled":
            op = shrink(op, 0.5)
            method = "flow"
        return self.model.transport(source_state, c[0] + d[0], method, op)

    def decode(self, state, seed=17):
        b = self.model.codec
        if state.shape != (b.width,) or not np.isfinite(state).all():
            raise ValueError("Invalid endpoint vector")
        return self.readout.decoder(b.basis, 128, seed).decode(b.lift(state), 2)

    def predict(self, counts, target, seed=17, method="flow"):
        if counts.shape != (128, len(self.model.genes)):
            raise ValueError("Expected 128 control cells in training gene order")
        x = self.encode(counts)
        z = self.transport(x, target, method)
        return self.decode(z, seed), x, z
