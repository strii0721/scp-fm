"""Compare dictionary measurements under observed-only and full-reference fitting."""

import os
import sys

from src.cli.scp_fm.exp_198 import configs, initial, load, out, panels
from src.cli.scp_fm.score_184 import Compare, prediction, readout


class Assess(Compare):
    config = [*configs, "soft_full", "radial_full", "wave_full"]
    origin = out

    @staticmethod
    def load(k, d):
        if k.endswith("_full"):
            return load(k[:-5], d).objective(False)
        return load(k, d)

    @staticmethod
    def variants(k, swap=False):
        yield k, {}


if __name__ == "__main__":
    for action in sys.argv[1:] or ["readout", "predict"]:
        for panel in ["H1", *panels]:
            workers = int(os.getenv("WORKERS", 5))
            if action == "readout":
                readout(panel, workers, Assess, initial, [("base", "base")])
            elif action == "predict":
                prediction(panel, workers, Assess, initial, ["base"])
            else:
                raise ValueError(action)
