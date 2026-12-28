"""Use identical draws and reference hashing as the separate-margin baseline."""

import os
import sys

from src.cli.scp_fm.exp_192 import configs, load, old, out, panels
from src.cli.scp_fm.score_184 import Compare, prediction, readout


class Assess(Compare):
    config = configs
    origin = out
    load = staticmethod(load)

    @staticmethod
    def variants(k, swap=False):
        yield k, {}
        if k == "r64":
            for mode in ("off", "adapt", "shared"):
                yield k + "_" + mode, dict(margins=mode)
            if swap:
                yield k + "_source", None


if __name__ == "__main__":
    action = sys.argv[1:] or ["readout", "predict"]
    for task in action:
        for panel in ["H1", *panels]:
            workers = int(os.getenv("WORKERS", 6))
            if task == "readout":
                readout(panel, workers, Assess, old, [("base", "base")])
            elif task == "predict":
                prediction(panel, workers, Assess, old, ["base"])
            else:
                raise ValueError(task)
