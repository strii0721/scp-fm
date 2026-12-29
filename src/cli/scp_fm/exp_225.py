"""Check whether a calibrated nonnegative tail survives integer generation."""

import json
import os
import sys

import numpy as np

from src.cli.scp_fm.exp_209 import Assess as Original
from src.cli.scp_fm.exp_209 import models, panels, prediction, readout, root, sample
from src.cli.scp_fm.exp_209 import out as reference

out = root.parent / "exp_225"
styles = ["normal", "atom_4"]


class Assess(Original):
    origin = out

    @staticmethod
    def variants(k, swap=False):
        for style in styles:
            yield k + "_" + style, {}

    @staticmethod
    def read(m, key, y, draw):
        for style in styles:
            u, x = sample(m, m.completion, y, draw, style)
            yield key + "_" + style, u, x


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", 5))
    assert (
        json.loads((out.parent / "exp_224" / "decision.json").read_text())["chosen"]
        == "atom_4"
    )
    anchors = [k + "_normal" for k in models]
    for action in sys.argv[1:] or ["predict", "readout"]:
        for panel in ["H1", *panels]:
            if action == "predict":
                prediction(panel, workers, Assess, reference, anchors)
                a = np.load(out / panel / "proper.npz")
                b = np.load(reference / panel / "proper.npz")
                for name in anchors:
                    np.testing.assert_allclose(
                        a["values"][:, :, list(a["arms"]).index(name)],
                        b["values"][:, :, list(b["arms"]).index(name)],
                        atol=1e-7,
                    )
            elif action == "readout":
                readout(panel, workers, Assess, reference, [(k, k) for k in anchors])
            else:
                raise ValueError(action)
