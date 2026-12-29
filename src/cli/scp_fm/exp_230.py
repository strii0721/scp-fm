"""Reusable matched-budget population readout and count predictions."""

import os
import sys

from src.cli.scp_fm.exp_202 import out as compact
from src.cli.scp_fm.exp_227 import configs, keys, load, panels
from src.cli.scp_fm.exp_227 import out as prior
from src.cli.scp_fm.score_184 import Compare, prediction, readout

out = prior.parent / "exp_230"


def compare(dest, models, loader, anchors=keys, jobs=None, reference=compact):
    class Assess(Compare):
        probabilistic = True
        config = models
        origin = dest
        load = staticmethod(loader)

        @staticmethod
        def variants(k, swap=False):
            yield k, {}

    workers = int(os.getenv("WORKERS", 5))
    for job in jobs or ["readout", "predict"]:
        for panel in ["H1", *panels]:
            if job == "readout":
                readout(panel, workers, Assess, reference, [(k, k) for k in anchors])
            elif job == "predict":
                prediction(panel, workers, Assess, reference, anchors)
            else:
                raise ValueError(job)


def get(k, d):
    return load(k, prior / d.name)


if __name__ == "__main__":
    compare(out, configs, get, jobs=sys.argv[1:])
