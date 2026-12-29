"""Repeat both assessments, with two anchors."""

import os
import sys

from src.cli.scp_fm.exp_202 import configs, load, original, out, panels
from src.cli.scp_fm.score_184 import Compare, prediction, readout


class Assess(Compare):
    config = configs
    origin = out
    load = staticmethod(load)

    @staticmethod
    def variants(k, swap=False):
        yield k, {}


if __name__ == "__main__":
    for task in sys.argv[1:] or ["predict", "readout"]:
        for panel in ["H1", *panels]:
            workers = int(os.getenv("WORKERS", 5))
            if task == "readout":
                readout(
                    panel,
                    workers,
                    Assess,
                    original,
                    [("base", "base"), ("top16", "top16")],
                )
            elif task == "predict":
                prediction(panel, workers, Assess, original, ["base", "top16"])
            else:
                raise ValueError(task)
