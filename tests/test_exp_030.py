from types import SimpleNamespace

import numpy as np
import torch

from src.evaluation.exp_030 import control_rows, evaluate, summarize
from src.evaluation.pop_diagnosis import read_rows


def test_control_splits_and_replay(tmp_path):
    data = SimpleNamespace(
        c1=np.arange(8),
        c2=np.arange(8, 22),
        genes=list("abcdefgh"),
        x=np.abs(np.random.default_rng(1).normal(size=(22, 8))).astype("f"),
        test={},
    )
    cfg = {"evaluation": {"seed": 42, "rounds": 3, "fdr": 0.05}}
    for r in range(3):
        a, b, bs = control_rows(cfg, data, r)
        assert (len(a), len(b), len(bs)) == (8, 14, 8)
        assert not (set(a) & set(b))
        assert set(bs) <= set(a)
        if not r:
            np.testing.assert_array_equal(a, data.c1)

    class Decoder:
        gene_dim = 8

        def __call__(self, p, z):
            return p

    model = SimpleNamespace(encoder=torch.nn.Identity(), decoder=Decoder())
    arms = [("mmd", 17), ("mk_mmd", 17)]
    for loss, seed in arms:
        out = tmp_path / loss / f"seed_{seed}"
        out.mkdir(parents=True)
        evaluate(cfg, data, model, seed, "cpu", out)
    summarize(cfg, tmp_path, arms)
    scores = {r.pop("source"): r for r in read_rows(tmp_path / "scores.csv")}
    assert scores["measured"] == scores["mmd"] == scores["mk_mmd"]
    assert float(scores["measured"]["E_0"]) == 0
    assert len(read_rows(tmp_path / "frequencies.csv")) == 32
