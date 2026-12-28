"""Full input invariants and equivalence to the reusable 16-level model."""

import numpy as np
import pytest
import torch

from src.nn.pop_fm.epsilon.restore_blocks import PopFMBlocks
from src.review.epsilon.fit import basis, fit_model, restore
from src.review.epsilon.shared import checked_plan, mean, sample


def test_shared_projection_and_decoded_indices():
    rng = np.random.default_rng(652)
    x = rng.uniform(size=(48, 11)).astype("f4")
    train = np.arange(36)
    groups = np.repeat(np.arange(6), 6)
    pools = np.split(train, 6)
    cfg = {"capacity": 9, "depth": 16, "fit_block": 16}
    genes = np.array([f"g{i}" for i in range(x.shape[1])])
    params = dict(genes=genes, **basis(x, train, pools, 9, cfg, "cpu"))
    models = {s: fit_model(x, pools, params, s, 16, "cpu") for s in (17, 43)}
    data = x[36:45]
    out, rank, _, _ = restore(models, data)
    assert rank == len(data)
    for seed, model in models.items():
        ref = PopFMBlocks.fit(
            x[train], genes=genes, conditions=groups, config=dict(cfg, seed=seed)
        )
        assert ref._id == model._id
        code = ref.encode(data, genes=genes)
        rng_seed = [12121, 1, 0, seed, 0, 2]
        simulated = sample(out[seed], 128, rng_seed)
        reconstructed = ref._net.tree.centers.numpy()[simulated].reshape(128, -1)[
            :, : len(genes)
        ]
        np.testing.assert_array_equal(
            reconstructed, ref.decode(code, cells=128, seed=rng_seed).numpy()
        )


def test_full_input_when_rank_is_limited():
    x = np.random.default_rng(42).random((17, 4), dtype="f4")
    m = PopFMBlocks.fit(
        x[:10],
        genes=list("abcd"),
        conditions=np.arange(10) % 2,
        config={"capacity": 4, "fit_block": 2, "depth": 6, "seed": 17},
    )
    out, rank, _, _ = restore({17: m}, x[10:])
    assert rank == 5
    expected = m._net.decode(
        m._net.encode(torch.from_numpy(x[10:])), support_size=7, cells=16, seed=33
    )
    assert len(out[17]) == 7
    np.testing.assert_array_equal(
        m._net.tree.centers.numpy()[sample(out[17], 16, 33)].reshape(16, -1),
        expected.numpy(),
    )


def test_reference_cap_keeps_whole_encoder_input():
    a = np.ones((1006, 3), dtype="f4")
    groups = {"held": np.arange(5, 1006)}
    truth = {"held": np.arange(5, 1005)}
    args = a, ["g1", "g2", "g3"], {"train": [0, 1, 2]}, {"val": [3, 4]}, groups, truth
    assert checked_plan(*args, "observed")["held"] == {
        "input": 1001,
        "reference": 1000,
        "output": 1000,
    }
    assert checked_plan(*args, 512)["held"]["output"] == 512
    with pytest.raises(ValueError, match="overlapping"):
        checked_plan(*args[:4], {"held": [1, 5]}, truth, "observed")


def test_strict_summary():
    assert mean([{"a": {"score": 2}}, {"a": {"score": 4}}]) == {"a": {"score": 3}}
    with pytest.raises(ValueError):
        mean([{"a": 0}, {"b": 0}])
    with pytest.raises(ValueError):
        mean([np.nan, 0])
