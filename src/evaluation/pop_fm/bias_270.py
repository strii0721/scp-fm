"""Check exactly the same 129 codes under finite and independent sampling."""

import math

import numpy as np

from src.cli.pop_fm.exp_270 import OUT, PANELS, cohort
from src.data.pop_fm.observed import save_json
from src.evaluation.pop_fm.checks_270 import candidates, rel


def exact_pair(enc, two):
    """Equal mass two-point law; also fixed finite pool with 128 copies each."""
    ref = enc.encode(two)
    full = enc.encode(np.repeat(two, [128, 128], axis=0))
    finite = np.zeros(ref.shape, dtype=np.float64)
    iid = finite.copy()
    for k in range(129):
        c = math.comb(128, k)
        samples = np.repeat(two, [k, 128 - k], axis=0)
        code = enc.encode(samples)
        iid += (c / 2**128) * code
        finite += (c * c / math.comb(256, 128)) * code
    return {
        "iid": rel(iid, ref),
        "finite": rel(finite, full),
        "duplication": rel(full, ref),
    }


def audit(panel):
    x, genes, info = cohort(panel)
    result = {}
    two = x[0, :2]
    assert not np.array_equal(*two)
    for enc in candidates(panel, genes, True):
        r = exact_pair(enc, two)
        result[enc.name] = r
        print(panel, enc.name, r, flush=True)
    assert len(result) == 20
    save_json(OUT / panel / "finite.json", {**info, "results": result})


if __name__ == "__main__":
    for name in PANELS:
        audit(name)
