"""Out-of-sample conditional prediction and a separate oracle readout experiment."""

import os
import sys

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_137 import out
from src.cli.scp_fm.panel_eval import run

if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", "10"))
    for panel in sys.argv[1:] or [*panels, "H1"]:
        dest = out / panel
        run(panel, dest, dest, "validation", workers)
