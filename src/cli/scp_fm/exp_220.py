"""End-to-end count verification of a constrained, target-blind learned reader."""

import os
import sys

import numpy as np

from src.cli.pop_fm.exp_215 import keys
from src.cli.pop_fm.exp_218 import selected
from src.cli.scp_fm.exp_211 import compact, load, panels
from src.cli.scp_fm.score_184 import Compare, prediction, readout
from src.nn.pop_fm.beta.compact.gate import attach

out = compact.parent / "exp_220"


class Assess(Compare):
    config = keys
    origin = out
    probabilistic = True

    @staticmethod
    def load(k, d):
        m = load(k, d.name)
        m.learned = attach(m, selected())
        return m

    @staticmethod
    def variants(k, swap=False):
        yield k, {}
        yield k + "_gate", {}

    @staticmethod
    def read(m, k, y, draw):
        yield k, m.targets(y)[0], m.decode(y, draw)
        alt = m.learned
        yield k + "_gate", alt.targets(y)[0], alt.decode(y, draw)

    def generate(self, i, source, draw):
        for k, (m, c, d) in self.fields.items():
            ctx = c[i], d[i]
            z = m.coordinates(m.encode(source))
            y = m.transport(z, ctx)
            other = m.learned
            np.testing.assert_array_equal(z, other.coordinates(other.encode(source)))
            np.testing.assert_array_equal(y, other.transport(z, ctx))
            yield k, m.decode(y, draw)
            yield k + "_gate", other.decode(y, draw)


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", 5))
    for job in sys.argv[1:] or ["readout", "predict"]:
        for panel in ["H1", *panels]:
            if job == "readout":
                readout(panel, workers, Assess, compact, [(k, k) for k in keys])
            elif job == "predict":
                prediction(panel, workers, Assess, compact, keys)
            else:
                raise ValueError(job)
