"""Reallocate the dimensions saved on shape to gene measurements."""

import json
import sys
from dataclasses import replace

import numpy as np

from src.cli.pop_fm.exp_152 import previous, root
from src.cli.pop_fm.kolf import panels
from src.nn.pop_fm.beta.allocation.allocation import Allocated, allocation
from src.nn.scp_fm.omega import OmegaFlow, training_moments
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_153"
budget = {
    "b4096": (2, 32, 3728),
    "b5120": (2, 32, 4752),
    "b5316": (2, 32, 4948),
    "b5314": (4, 64, 4832),
}
labels = [
    "psi",
    "g0_l0",
    "g0_l32",
    "g1_l32",
    "g2_l32",
    "g4_l32",
    "g8_l32",
    "g4_l0",
    "g4_l64",
    "g4_l224",
    "g8_l224",
    *budget,
]


def fit(panel):
    source = AllocatedFlow.load(previous / panel / "psi")
    train = dict(np.load(root / panel / "training.npz"))
    b = source.field.codec.model.codec
    costs = np.load(out.parent / "exp_141" / panel / "table.npy")
    p = out / panel
    p.mkdir(exist_ok=True, parents=True)
    np.testing.assert_array_equal(np.sort(allocation(costs, 4320, 0.9))[::-1], b.ranks)
    cache = training_moments(source, train)
    details = {}
    for name, (q, r, d) in budget.items():
        means = Allocated.build(b, "blend", allocation(costs, d, 0.9), True)
        means = replace(means, strategy=b.strategy)
        model = OmegaFlow.fit_from(source, train, q, r, means, cache)
        assert int(name[1:]) - 96 + b.extra.shape[1] == model.width
        model.save(p / name)
        saved = OmegaFlow.load(p / name)
        np.testing.assert_array_equal(saved.field.scale, model.field.scale)
        details[name] = dict(
            width=model.width,
            bytes=4 * model.width,
            genes=means.n_mean,
            shape=model.width - means.n_mean - 49,
            rank=means.ranks.tolist(),
        )
        print(panel, name, details[name]["width"])
    (p / "audit.json").write_text(json.dumps(details, indent=2))


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        fit(panel)
