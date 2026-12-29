"""Test the cell flow in the complete group velocity and integer generation path."""

import sys

import torch

from src.cli.pop_fm.exp_245 import out as src
from src.cli.scp_fm.exp_230 import compare
from src.cli.scp_fm.exp_233 import load as earlier
from src.cli.scp_fm.exp_233 import train_seeds
from src.nn.pop_fm.beta.compact.cell_flow import MODES, CellFlow
from src.nn.pop_fm.beta.compact.cell_readout import decode

out = src.parent / "exp_246"
names = ["m2816", "normal"] + [k + suffix for k in MODES for suffix in ("", "_tail")]


class Reader:
    def __init__(self, m, net, tail):
        self.m = m
        self.net = net
        self.tail = tail

    def __getattr__(self, name):
        return getattr(self.m, name)

    def decode(self, z, seed=17):
        return decode(self.m, z, self.net, seed, tail=self.tail)


def load(key, d):
    m = earlier("m2816", train_seeds[0], d.name)
    if key == "m2816":
        return m
    if key == "normal":
        return Reader(m, None, False)
    net = CellFlow.load(src / d.name / key.removesuffix("_tail") / "flow.pt")
    return Reader(m, net, key.endswith("_tail"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    compare(out, names, load, ["m2816"], jobs=sys.argv[1:])
