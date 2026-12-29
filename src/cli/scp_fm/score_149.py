import sys

import torch

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_149 import out
from src.cli.scp_fm.score_148 import cfg, evaluate

if __name__ == "__main__":
    torch.set_num_threads(1)
    for panel in sys.argv[1:] or ["H1", *panels]:
        for seed in cfg["seeds"]:
            evaluate(panel, seed, out)
