from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.data.sampling.pooled_sampling import (
    evaluation_draw,
    make_plan,
    reconstruct,
    save_output,
)


@pytest.mark.parametrize(
    "target,repeats", [(4, 1), (128, 2), (256, 3), (500, 4), (512, 5), (1000, 8)]
)
def test_draw(target, repeats):
    d = evaluation_draw(
        np.arange(350), target, 128, split=1, round_id=0, index=3, random_seed=42
    )
    assert len(d.batches) == repeats and len(d.keep) == target
    assert all(len(a) == len(set(a)) == 128 for a in d.batches)
    assert len(np.unique(d.keep)) == target
    assert (d.keep < repeats * 128).all()
    if repeats > 1:
        assert not np.array_equal(d.batches[0], d.batches[1])


def test_exact_pool_and_small_inputs(tmp_path):
    data = SimpleNamespace(
        test={"A": np.arange(4), "B": np.arange(4, 134)},
        x=np.arange(402, dtype=np.float32).reshape(-1, 3),
    )
    first = {
        "A": data.test["A"],
        "B": np.random.default_rng([42, 0, 1, 0, 1]).choice(
            data.test["B"], 128, replace=False
        ),
    }
    pop = SimpleNamespace(cells=128, split=1, inputs=[first], data=data)
    plan = make_plan(pop, {"target_cells": 512}, 42, 0)
    for rows in plan["A"].batches:
        np.testing.assert_array_equal(rows, np.arange(4))

    class Fake(torch.nn.Module):
        def forward(self, x, noise):
            assert x.shape[1] in (4, 128)
            return x[:, :1] + noise

    model = Fake()
    out = reconstruct(model, pop, plan, 17, 42, 0, "cpu", 3)
    for i, (label, d) in enumerate(plan.items()):
        blocks = []
        for j, ids in enumerate(d.batches):
            rng = np.random.default_rng([42, 1, 1, 17, 0, i] + ([j] if j else []))
            blocks.append(
                data.x[ids[0]] + rng.standard_normal((128, 3), dtype=np.float32)
            )
        np.testing.assert_array_equal(np.concatenate(blocks)[d.keep], out[label])
    path = tmp_path / "reconstructed.npz"
    save_output(path, out, plan)
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(
            f["expression"], np.concatenate(list(out.values()))
        )
        np.testing.assert_array_equal(f["offsets"], [0, 512, 1024])
        assert f["row_offsets"][5] == 20
    obs = make_plan(pop, {"target_cells": "observed"}, 42, 0)
    assert [len(v.keep) for v in obs.values()] == [4, 130]
    assert [len(v.batches) for v in obs.values()] == [1, 2]
