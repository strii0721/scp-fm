"""Build and audit training-only per-gene and pairwise descriptors."""

import sys
import time

import numpy as np

from src.cli.scp_fm.exp_211 import panels, partition, root
from src.nn.sc_fm.pair_context import fields, split

out = root.parent / "exp_221"


def build(panel, roles, d):
    tic = time.perf_counter()
    d.mkdir(exist_ok=True, parents=True)
    bg, _, train, _, genes = partition(panel, "train")
    queries = [partition(panel, r)[2] for r in roles]
    ix = np.concatenate(queries)
    assert len(set(ix)) == len(ix) and np.array_equal(ix[: len(train)], train)
    halves = []
    for i, (ids, corr, stats) in enumerate(split(bg, ix, verify=True)):
        np.savez(
            d / f"half_{i}.npz",
            features=corr,
            stats=stats,
            idx=ix,
            names=genes[ix],
            rows=ids,
        )
        halves.append(corr)
        print(
            panel,
            i,
            len(ids),
            corr.shape,
            round(time.perf_counter() - tic, 2),
            flush=True,
        )
    a, b = halves
    score = np.einsum("ijk,ijk->ik", a, b, dtype=float)
    power = np.sqrt(
        np.einsum("ijk,ijk->ik", a, a, dtype=float)
        * np.einsum("ijk,ijk->ik", b, b, dtype=float)
    )
    cosine = score / power.clip(1e-8)
    np.savez(
        d / "audit.npz",
        fields=fields,
        cosine=cosine,
        power=power,
        roles=roles,
        sizes=[len(q) for q in queries],
        names=genes[ix],
        idx=ix,
    )
    print(panel, "paired", cosine.mean(0).round(3), flush=True)


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        build(panel, ["train", "validation"], out / panel)
