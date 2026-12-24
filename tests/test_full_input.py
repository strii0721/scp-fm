from types import SimpleNamespace

import numpy as np
import torch

from src.data.full_input import reconstruct_full
from src.data.pooled_sampling import evaluation_draw, reconstruct


class Echo(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shapes = []

    def forward(self, x, noise):
        self.shapes.append((tuple(x.shape), tuple(noise.shape)))
        return noise


def test_full_inputs_and_paired_decoder_noise():
    test = {"a": np.arange(4), "b": np.arange(4, 504)}
    full = {"a": test["a"], "b": np.arange(4, 604)}
    pop = SimpleNamespace(
        cells=128,
        split=2,
        data=SimpleNamespace(
            x=np.zeros((604, 4), dtype=np.float32), test=test, full_test=full
        ),
    )
    plan = {
        k: evaluation_draw(v, 512, 128, split=2, round_id=1, index=i, random_seed=39)
        for i, (k, v) in enumerate(test.items())
    }
    expected = reconstruct(Echo(), pop, plan, 17, 39, 1, "cpu", 4)
    model = Echo()
    pred, used = reconstruct_full(model, pop, plan, 17, 39, 1, "cpu")
    assert model.shapes == [((1, 4, 4), (1, 512, 4)), ((1, 600, 4), (1, 512, 4))]
    for k in test:
        np.testing.assert_array_equal(pred[k], expected[k])
        np.testing.assert_array_equal(used[k].batches[0], full[k])
        np.testing.assert_array_equal(used[k].keep, np.arange(512))


def test_full_variable_counts():
    test = {"a": np.arange(5), "b": np.arange(5, 196)}
    pop = SimpleNamespace(
        cells=128,
        split=1,
        data=SimpleNamespace(x=np.ones((196, 3), dtype=np.float32), test=test),
    )
    plan = {
        k: evaluation_draw(v, len(v), 128, split=1, round_id=0, index=i, random_seed=22)
        for i, (k, v) in enumerate(test.items())
    }
    model = Echo()
    pred, _ = reconstruct_full(model, pop, plan, 17, 22, 0, "cpu")
    assert model.shapes == [((1, 5, 3), (1, 5, 3)), ((1, 191, 3), (1, 191, 3))]
    assert len(pred["a"]) == 5 and len(pred["b"]) == 191
