"""Synthetic checks of matched correlation training and model selection."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from src.cli import train_probe as train
from src.data.probe_features import ProbeFeatures
from src.nn.pop_encoder import PopulationEncoder
from src.utils.config import load_config

CPU = torch.device("cpu")


def test_registered_probe_layout():
    cfg = load_config("configs/experiments/exp_014.yaml")
    with torch.device("meta"):
        probe = train.make_probe(cfg)
    assert tuple(type(layer) for layer in probe) == (
        nn.Flatten,
        nn.Linear,
        nn.SiLU,
        nn.Linear,
        nn.Tanh,
    )
    assert probe[0].start_dim == 1
    assert (probe[1].in_features, probe[1].out_features) == (33 * 512, 512)
    assert (probe[3].in_features, probe[3].out_features) == (512, 19900)


def test_loss_averages_populations_and_ignores_invalid_pairs():
    pred = torch.tensor(
        [[1.0, 3.0, 7.0], [2.0, 7.0, 7.0], [7.0, 7.0, 7.0]], requires_grad=True
    )
    valid = torch.tensor(
        [[True, True, False], [True, False, False], [False, False, False]]
    )
    target = torch.zeros_like(pred)
    errors, keep = train.mse_by_population(pred, target, valid)
    assert keep.tolist() == [True, True, False]
    torch.testing.assert_close(errors, torch.tensor([5.0, 4.0, 0.0]))
    errors[keep].mean().backward()
    torch.testing.assert_close(
        pred.grad, torch.tensor([[0.5, 1.5, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    assert train.validate(nn.Identity(), pred, target, valid, 1) == pytest.approx(4.5)


def test_sampling_preserves_condition_and_has_no_within_draw_repeats():
    pools = [np.arange(9), np.arange(12, 24)]
    args = ([17, 0, 0, 2, 31], 8, 3, 6)
    rows = train.batch_indices(pools, *args)
    assert rows.shape == (8, 3, 6)
    np.testing.assert_array_equal(rows, train.batch_indices(pools, *args))
    assert not np.array_equal(
        rows, train.batch_indices(pools, [17, 0, 0, 3, 31], 8, 3, 6)
    )
    for draw in rows.reshape(-1, 6):
        assert len(set(draw)) == 6
        assert sum(set(draw).issubset(pool) for pool in pools) == 1
    with pytest.raises(ValueError):
        train.batch_indices([np.arange(4)], *args)


def tiny_problem(empty_split=None):
    cfg = load_config("configs/experiments/exp_014.yaml")
    cfg["model"].update(num_centers=2, latent_dim=8)
    cfg["probe"]["hidden_dim"] = 6
    cfg["evaluation"]["genes"] = 4
    cfg["cells"] = 4
    cfg["train"].update(
        epochs=5,
        min_epochs=2,
        steps_per_epoch=2,
        warmup_steps=1,
        batch_size=2,
        validation_batches=2,
        lr_patience=1,
        early_stop_patience=2,
    )
    line = SimpleNamespace(
        x=np.random.default_rng(1).random((32, 6), dtype=np.float32),
        train=[np.arange(8), np.arange(8, 16)],
        validation=[np.arange(16, 24), np.arange(24, 32)],
    )
    if empty_split:
        line.x[np.concatenate(getattr(line, empty_split))] = 0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        encoder = PopulationEncoder(6, 2, 8, 12)
        # Identical inputs for all sources isolate the fitting and stopping logic.
        features = {
            s: ProbeFeatures(line, encoder, np.arange(4), CPU, 5)
            for s in cfg["sources"]
        }
    return cfg, line, features


def test_matched_draws_and_initializations_have_independent_best_checkpoints(
    tmp_path, monkeypatch
):
    cfg, line, features = tiny_problem()
    # Synthetic validation curves force three different stopping or selection epochs.
    curves = [[0.2, 0.25, 0.24], [0.22, 0.2, 0.15, 0.13, 0.11], [0.33, 0.2, 0.25, 0.24]]
    model_ids = {}
    seen = [[] for _ in curves]
    fixed_validation = []

    def scripted_validation(model, populations, target, valid, size):
        idx = model_ids.setdefault(model, len(model_ids))
        if not fixed_validation:
            fixed_validation.extend(x.clone() for x in (populations, target, valid))
        for x, y in zip((populations, target, valid), fixed_validation, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        seen[idx].append(train.initial_digest(model))
        return curves[idx][len(seen[idx]) - 1]

    monkeypatch.setattr(train, "validate", scripted_validation)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        init_hash = train.initial_digest(train.make_probe(cfg))
        fits = train.fit_probes(cfg, line, features, 17, 0, 1, tmp_path, CPU)
    assert fits.keys() == features.keys()
    ids = np.load(tmp_path / "validation.npy")
    np.testing.assert_array_equal(
        ids, train.batch_indices(line.validation, [17, 0, 1, 74], 2, 2, 4)
    )
    assert (ids >= 16).all()
    for i, source in enumerate(features):
        record = fits[source]
        assert record["initial_sha256"] == init_hash
        assert record["validation_sha256"] == hashlib.sha256(ids).hexdigest()
        assert record["epochs"] == len(curves[i])
        assert record["best_epoch"] == int(np.argmin(curves[i])) + 1
        assert record["validation"] == min(curves[i])
        assert record["stop_reason"] == ("max_epochs" if i == 1 else "early_stopping")
        history = json.loads((tmp_path / source / "history.json").read_text())
        for epoch, row in enumerate(history):
            draws = train.batch_indices(line.train, [17, 0, 1, epoch, 31], 2, 2, 4)
            assert row["draw_sha256"] == hashlib.sha256(draws).hexdigest()
            assert row["validation"] == curves[i][epoch]
            assert row["updates"] == (epoch + 1) * 2
        saved = train.make_probe(cfg)
        saved.load_state_dict(
            torch.load(
                tmp_path / source / "best.pt", map_location=CPU, weights_only=True
            )
        )
        assert train.initial_digest(saved) == seen[i][record["best_epoch"] - 1]
    # After the first two updates all three models still yield identical weights.
    assert len({digests[0] for digests in seen}) == 1


@pytest.mark.parametrize("split", ["train", "validation"])
def test_all_invalid_split_cannot_select_a_checkpoint(tmp_path, split):
    cfg, line, features = tiny_problem(split)
    with pytest.raises(ValueError, match="No valid"):
        train.fit_probes(cfg, line, features, 17, 0, 1, tmp_path, CPU)
    assert not list(tmp_path.glob("*/best.pt"))
