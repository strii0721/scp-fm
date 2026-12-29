"""Replicate strict H1 recovery on the deployable group codes."""

import os

from src.cli.pop_fm.exp_194 import load, main, out, run
from src.cli.scp_fm.exp_233 import keys, train_seeds
from src.cli.scp_fm.exp_233 import load as compact

if __name__ == "__main__":
    models = {"comp_reference": load("comp5158", main / "H1")}
    models.update({k: compact(k, train_seeds[0], "H1") for k in keys})
    run(models, out.parent / "exp_238", int(os.getenv("WORKERS", 3)))
