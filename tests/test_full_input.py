from types import SimpleNamespace

import numpy as np
import torch

from src.data.sampling.full_input import reconstruct_full
from src.data.sampling.pooled_sampling import evaluation_draw, reconstruct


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


def test_infer_full_direct_counts_and_label_selection():
    test = {"b": np.arange(4, 504), "a": np.arange(4)}
    pop = SimpleNamespace(
        split=1,
        cells=128,
        data=SimpleNamespace(x=np.ones((504, 4), dtype=np.float32), test=test),
    )
    model = Echo()

    def generate(count, label=None, r=0):
        return reconstruct_full(
            model, pop, None, 43, 123, r, "cpu", output_cells=count, condition=label
        )

    fixed, plan = generate(512)
    assert model.shapes == [((1, 4, 4), (1, 512, 4)), ((1, 500, 4), (1, 512, 4))]
    assert [len(plan[k].batches) for k in ("a", "b")] == [1, 1]
    for label, rows in test.items():
        np.testing.assert_array_equal(plan[label].batches[0], rows)
    selected, _ = generate(512, "b")
    assert list(selected) == ["b"] and len(model.shapes) == 3
    np.testing.assert_array_equal(selected["b"], fixed["b"])
    assert not np.array_equal(generate(512, "b", 1)[0]["b"], fixed["b"])
    measured, _ = generate("observed")
    assert measured["a"].shape == (4, 4)
    assert measured["b"].shape == (500, 4)
    assert generate(1, "b")[0]["b"].shape == (1, 4)


def test_invalid_direct_request_is_rejected_before_encoding():
    import pytest

    model = Echo()
    pop = SimpleNamespace(
        data=SimpleNamespace(x=np.zeros((4, 2), np.float32), test={"a": np.arange(4)}),
        split=0,
    )
    for bad in [0, -2, 1.5, True, None, "invalid"]:
        with pytest.raises(ValueError, match="positive output count"):
            reconstruct_full(model, pop, None, 43, 12, 0, "cpu", output_cells=bad)
    with pytest.raises(ValueError, match="Unknown test condition"):
        reconstruct_full(
            model, pop, None, 43, 12, 0, "cpu", output_cells=5, condition="Z"
        )
    assert not model.shapes
