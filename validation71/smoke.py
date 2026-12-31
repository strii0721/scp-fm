"""Integration/finite-value checks on a calibration block only; no model selection."""

import argparse
import time
import torch
from .data import Data, SEEDS
from .sampling import Block
from .codec import Codec
from .run import evaluate_round


@torch.no_grad()
def check(exp):
    db = Data()
    b = max(db.groups["cal"], key=lambda x: len(db.groups["cal"][x]))
    block = Block(db, "cal", b)
    model = Codec(exp, SEEDS[0])
    start = time.time()
    for t in range(2):
        for single, pair in evaluate_round(block, model, t, 6):
            assert all(
                x.shape == (block.k,) and torch.isfinite(x).all()
                for x in single.values()
            )
            assert all(
                x.shape == (block.k, block.k) and torch.isfinite(x).all()
                for x in pair.values()
            )
            assert torch.allclose(pair["J"], pair["J"].T)
            for v in pair.values():
                assert v.diagonal().abs().max() < 1e-8
    print(
        "calibration integration",
        b,
        block.k,
        exp,
        time.time() - start,
        model.trace(),
        torch.cuda.max_memory_allocated(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("exp", type=int)
    check(p.parse_args().exp)
