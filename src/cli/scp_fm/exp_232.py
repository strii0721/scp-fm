"""A common output calculation across original, shuffled and mixed measurements."""

import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_229 import (
    keys,
    layout,
    load,
    options,
    panels,
    root,
    short,
    stress,
)
from src.cli.scp_fm.exp_229 import out as reference
from src.cli.scp_fm.exp_230 import compare

out = reference.parent / "exp_232"


def more(task):
    panel, k = task
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    path = d / (k + "_stress.npz")
    old = np.load(reference / panel / path.name)
    np.testing.assert_array_equal(old["arms"], options())
    if path.exists():
        return
    m = short(k, panel)
    tr = np.load(root / panel / "training.npz")
    stress(path, m.field.codec.model.codec, tr["controls"], options(), fourth=True)


def get(k, d):
    return load(k, reference / d.name)


if __name__ == "__main__":
    assert options() == ["base", "shuffle", "w4_fit", "w8_fit"]
    with get_context("fork").Pool(int(os.getenv("WORKERS", 5))) as pool:
        pool.map(more, [(panel, k) for panel in ["H1", *panels] for k in keys])
    compare(out, layout(options()), get, jobs=sys.argv[1:])
