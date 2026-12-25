from types import SimpleNamespace

import numpy as np
import torch

from src.cli.pop_diagnosis import model_config
from src.evaluation.exp_032 import (
    evaluate,
    features,
    relative,
    ridge,
    statistics,
    summarize,
)
from src.evaluation.pop_diagnosis import read_rows
from src.nn.variant_019 import build
from src.utils.config import load_config


def test_reference_and_scaling():
    x = torch.tensor([[0.0, 2.0], [1.0, 0.0]])
    ref = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    torch.testing.assert_close(statistics(x, ref)[3], torch.tensor([0.5, 0.75]))
    arr = np.array([[1.0, 0.0], [4.0, 9.0]])
    np.testing.assert_allclose(relative(arr), [[0.5, 0], [1, 1]])


def test_ridge_mean_centered_dual():
    rng = np.random.default_rng(10)
    x, v, t = [torch.from_numpy(rng.normal(size=(n, 10))) for n in (5, 3, 2)]
    y, vy = [torch.from_numpy(rng.normal(size=(n, 2, 4))) for n in (5, 3)]
    pred, _ = ridge((x, v, t), (y, vy), [0.1])
    primal = t @ torch.linalg.solve(x.T @ x + torch.eye(10), x.T @ y.flatten(1))
    torch.testing.assert_close(pred, primal.float().reshape(2, 2, 4))


def test_frozen_context_and_scoring(tmp_path):
    cfg = load_config("configs/experiments/exp_032.yaml")
    cfg["model"].update(num_centers=2, latent_dim=4, enc_hidden_dim=8)
    cfg["variant"]["mlp"].update(width=10, hidden=16)
    cfg["cells"] = 4
    cfg["probe"]["mlp"].update(hidden=12, epochs=3, batch=3)
    cfg["probe"].update(draws=1, ridge=[0.01, 1.0])
    cfg["evaluation"].update(rounds=2, bootstrap=80)
    data = SimpleNamespace(
        train={
            "control": np.arange(20),
            "a": np.arange(20, 30),
            "b": np.arange(30, 40),
            "c": np.arange(40, 50),
        },
        valid={"d": np.arange(50, 60)},
        test={"e": np.arange(60, 80), "f": np.arange(80, 100)},
        c2=np.arange(10),
        genes=list("abcdefg"),
        x=np.random.default_rng(13).poisson(0.7, (100, 7)).astype("f"),
    )
    arms = [("mk_mmd", 17), ("mmd", 17)]
    for loss, seed in arms:
        torch.manual_seed(seed)
        model = (
            build(model_config(cfg, loss), 7, torch.device("cpu"))
            .requires_grad_(False)
            .eval()
        )
        p = model.encoder(torch.as_tensor(data.x[:20])[None])
        flat, h = features(model, p)
        torch.testing.assert_close(
            model.decoder.input(torch.cat((flat, torch.zeros(1, 7)), 1)), h
        )
        params = [a.detach().clone() for a in model.parameters()]
        path = tmp_path / loss / f"seed_{seed}"
        path.mkdir(parents=True)
        evaluate(cfg, data, model, seed, torch.device("cpu"), path)
        for a, b in zip(model.parameters(), params, strict=True):
            torch.testing.assert_close(a, b)
    summarize(cfg, tmp_path, arms)
    assert len(read_rows(tmp_path / "scores.csv")) == 14
    assert len(read_rows(tmp_path / "paired.csv")) == 40
