"""Evaluate response-axis deletion from known and forecast endpoints."""

import os
import sys

from src.cli.scp_fm.exp_206 import configs, load, original, out, panels
from src.cli.scp_fm.score_184 import Compare, prediction, readout


class Assess(Compare):
    config = configs
    origin = out
    load = staticmethod(load)

    @staticmethod
    def variants(k, swap=False):
        yield k, {}


if __name__ == "__main__":
    for task in sys.argv[1:] or ["readout", "predict"]:
        for panel in ["H1", *panels]:
            workers = int(os.getenv("WORKERS", 5))
            if task == "readout":
                readout(panel, workers, Assess, original, [("top16", "top16")])
            elif task == "predict":
                prediction(panel, workers, Assess, original, ["top16"])
            else:
                raise ValueError(task)
