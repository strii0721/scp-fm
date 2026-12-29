"""Paired fair ensemble comparison of conditional population decoding in three widths."""

import json
import os
import sys

from src.cli.pop_fm.exp_208 import models
from src.cli.pop_fm.exp_208 import out as previous
from src.cli.scp_fm.exp_202 import load as old
from src.cli.scp_fm.exp_202 import out as original
from src.cli.scp_fm.exp_202 import panels, root
from src.cli.scp_fm.score_184 import Compare, prediction, readout
from src.nn.pop_fm.beta.compact.conditional_draws import Completion
from src.nn.pop_fm.beta.allocation.innovations import Innovations
from src.nn.scp_fm.conditional_readout import sample

out = root.parent / "exp_209"
styles = ["poisson", "normal", "multiplier"]


class Assess(Compare):
    config = models
    origin = out
    probabilistic = True

    @staticmethod
    def load(k, d):
        m = old(k, original / d.name)
        m.completion = Completion(
            m.field.codec.model.codec,
            Innovations.load(previous / d.name / (k + ".npz")),
        )
        return m

    @staticmethod
    def variants(k, swap=False):
        yield k, {}
        for style in styles:
            yield k + "_" + style, {}

    @staticmethod
    def read(m, key, y, draw):
        forecast = m.decode(y, draw)
        yield key, m.targets(y)[0], forecast
        for style in styles:
            u, x = sample(m, m.completion, y, draw, style, pilot=forecast)
            yield key + "_" + style, u, x

    def generate(self, i, source, draw):
        for key, (m, c, d) in self.fields.items():
            z = m.coordinates(m.encode(source))
            y = m.transport(z, (c[i], d[i]))
            for k, _, x in self.read(m, key, y, draw):
                yield k, x


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", 5))
    assert (
        json.loads((previous / "decision.json").read_text())["chosen"] == "poisson_1.0"
    )
    for action in sys.argv[1:] or ["predict", "readout"]:
        for panel in ["H1", *panels]:
            if action == "predict":
                prediction(panel, workers, Assess, original, models)
            elif action == "readout":
                readout(panel, workers, Assess, original, [(k, k) for k in models])
            else:
                raise ValueError(action)
