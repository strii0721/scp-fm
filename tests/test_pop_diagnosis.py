from types import SimpleNamespace

import numpy as np
import torch

from src.cli.pop_fm.reconstruction.pop_diagnosis import model_config, validation
from src.data.benchmarks.poppert_norman import partition
from src.data.sampling.training_batches import TrainingBatches
from src.nn.pop_fm.alpha.mlp.variant_019 import build
from src.utils.config import load_config


def test_control_partition():
    labels = np.repeat(["control", "a", "b", "c"], [15, 3, 3, 4])
    split = partition(
        labels,
        {"val": ["b"], "test": ["a"]},
        {"targets": [1, 1, 1], "reference": 5, "control_seed": 42, "train_controls": 7},
    )
    np.testing.assert_equal(
        split["c2"], np.random.RandomState(42).choice(15, 5, replace=False)
    )
    np.testing.assert_equal(
        np.sort(np.r_[split["c1"], split["c2"], split["train"]["control"]]),
        np.arange(15),
    )
    assert list(split["train"]) == ["c", "control"]


def test_validation_and_small_groups():
    cfg = load_config("configs/base/pop_diagnosis.yaml")
    cfg["cells"] = 4
    data = SimpleNamespace(
        train={"control": np.arange(5)},
        valid={"a": np.arange(5, 8), "b": np.arange(8, 14)},
        test={"c": np.arange(14, 18)},
        x=np.arange(54, dtype=np.float32).reshape(18, 3),
    )
    plan = validation(cfg, data)
    assert plan.shape == (12, 2, 4)
    assert (plan[:, 0, -1] == -1).all()
    blocks, _ = next(
        TrainingBatches(data, cfg, 1, data.train, data.valid).batches(plan, "cpu")
    )
    assert [tuple(b.shape) for b in blocks] == [(1, 3, 3), (1, 4, 3)]
    assert set(plan[0, 1]) <= set(data.valid["b"])


def test_paired_models():
    cfg = load_config("configs/base/pop_diagnosis.yaml")
    cfg["model"].update(num_centers=2, latent_dim=4, enc_hidden_dim=8)
    cfg["variant"]["mlp"].update(width=10, hidden=16)
    models = []
    for name in ("mk_mmd", "mmd"):
        torch.manual_seed(17)
        models.append(build(model_config(cfg, name), 7, torch.device("cpu")))
    assert models[0].scales.tolist() == [0.5, 1, 2, 4] and models[1].scales is None
    for a, b in zip(*[m.parameters() for m in models], strict=True):
        torch.testing.assert_close(a, b)
    x, z = torch.randn(1, 35, 7), torch.randn(1, 19, 7)
    torch.testing.assert_close(models[0](x, z), models[1](x, z))
