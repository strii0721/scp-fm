from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.cli.pop_fm.reconstruction.pop_diagnosis import model_config
from src.cli.pop_fm.reconstruction.tune_decoder import tune
from src.nn.pop_fm.alpha.mlp.decoder_adjustment import FixedPopulation, prepare_schedule
from src.nn.pop_fm.alpha.mlp.variant_019 import build
from src.utils.config import load_config


def simple(seed=17, loss="mk_mmd"):
    cfg = load_config("configs/base/decoder_benchmark.yaml")
    cfg["model"].update(num_centers=2, latent_dim=4, enc_hidden_dim=8)
    cfg["variant"]["mlp"].update(width=10, hidden=16)
    cfg["cells"] = 4
    cfg["train"].update(
        steps_per_epoch=2,
        epochs=2,
        warmup_steps=1,
        batch_size=2,
        bf16=False,
        validation_batches=2,
        checkpoint_every=1,
    )
    torch.manual_seed(seed)
    return build(model_config(cfg, loss), 7, torch.device("cpu")), cfg


@pytest.mark.parametrize("loss", ["mk_mmd", "mmd"])
def test_freeze_and_tune(tmp_path, loss):
    original, cfg = simple(loss=loss)
    model = FixedPopulation(original)
    data = SimpleNamespace(
        train={"control": np.arange(6), "d": np.arange(6, 9)},
        valid={"a": np.arange(9, 14)},
        test={"b": np.arange(14, 18)},
        x=np.random.default_rng(32).random((18, 7), dtype=np.float32),
    )
    x = torch.tensor(data.x[:6])[None]
    z = torch.randn((1, 12, 7))
    torch.testing.assert_close(original(x, z), model(model.context(x), z))
    h = model.context(x)
    z0 = model.wz.clone()
    tune(model, data, cfg, 17, tmp_path, torch.device("cpu"), "a")
    assert not (tmp_path / "resume.pt").exists()
    assert (tmp_path / "final.pt").exists()
    assert not torch.equal(model.wz, z0)
    assert torch.equal(h, model.context(x))
    assert torch.equal(model.wp, original.decoder.input.weight[:, : model.wp.shape[1]])
    assert torch.equal(model.bp, original.decoder.input.bias)
    assert all(not p.requires_grad for p in model.encoder.parameters())


def test_schedule():
    spec = simple()[1]["train"]
    assert prepare_schedule(spec, 1) == spec["lr"]
    assert prepare_schedule(spec, 4) == spec["lr"] * spec["min_lr_ratio"]


def test_sourced_task_path():
    # Sourced helpers inherit $0 from the task wrapper.
    import subprocess
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    x = subprocess.run(
        [
            "bash",
            "-c",
            'uv() { echo "$*"; }; source scripts/_decoder_benchmark.sh exp_033 --stage prepare',
            "tasks/exp_033.sh",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    assert (
        "src.cli.pop_fm.reconstruction.decoder_benchmark --config configs/experiments/exp_033.yaml --stage prepare"
        in x.stdout
    )
