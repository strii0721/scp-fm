"""Replay synthetic checkpoints from every archived decoder family."""

import json

import pytest
import torch

from src.evaluation.replay_models import load_model
from src.nn.mlp_decoder import FrozenPopulationMLP
from src.nn.pop_autoencoder import PopAutoencoder
from src.nn.pop_v2 import PopulationV2
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config, save_effective_config


def archive(tmp_path, name):
    folder = tmp_path / name / "runs" / "B1_pop_17"
    folder.mkdir(parents=True)
    m = {
        "num_centers": 2,
        "latent_dim": 17,
        "dec_model_dim": 12,
        "enc_hidden_dim": 10,
        "enc_layers": 2,
        "dec_heads": 2,
        "dec_layers": 1,
        "dec_mlp_ratio": 2,
        "dec_param_mode": "v_skip",
    }
    cfg = {
        "runtime": {"exp_name": name},
        "model": m,
        "cases": ["B1"],
        "methods": ["pop"],
        "seeds": [17],
        "preprocess": {"expected_genes": 7},
    }
    if name == "exp_006":
        m.update(
            version=2,
            projection_dim=2,
            selected_genes=4,
            active_centers=1,
            quantile_segments=4,
            max_expression=9.21,
            profile_temperature=0.001,
            context_dims=4,
            marginal_hidden=8,
        )
        features = {
            "means": torch.full((1, 7), 0.4),
            "positive": torch.full((1, 7), 0.65),
            "knots": torch.ones(1, 7, 4),
            "selected": torch.arange(4),
            "basis": torch.eye(7)[:, :2],
            "components": torch.eye(7)[:3].unsqueeze(0),
            "variances": torch.ones(1, 7),
        }
        model = PopulationV2(7, m, "pop", features)
    elif name == "exp_009":
        cfg.update(
            frozen={"source": "exp_002"}, mlp={"width": 12, "hidden": 16, "blocks": 1}
        )
        model = FrozenPopulationMLP(PopAutoencoder(7, m).encoder, 7, m, cfg["mlp"])
    else:
        if name == "exp_010":
            m["normalize_value_input"] = False
        model = PopAutoencoder(7, m)
    save_effective_config(cfg, folder / "config.yaml")
    torch.save(model.state_dict(), folder / "best.pt")
    done = {
        "job": ["B1", 17, "pop"],
        "revision": "test",
        "fit": {"revision": "test", "weights_sha256": checksum(folder / "best.pt")},
        "encoder_parameters": sum(t.numel() for t in model.encoder.parameters()),
        "decoder_parameters": sum(t.numel() for t in model.decoder.parameters()),
    }
    (folder / "done.json").write_text(json.dumps(done))
    return folder, model.requires_grad_(False).eval()


@pytest.mark.parametrize("experiment", ["exp_002", "exp_006", "exp_009", "exp_010"])
def test_replay_matches_original_and_checks_weights(tmp_path, experiment):
    folder, original = archive(tmp_path, experiment)
    x = torch.rand(2, 4, 7)
    z = torch.randn(2, 4, 7)
    rng = torch.random.get_rng_state()
    restored = load_model(folder, "cpu")
    torch.testing.assert_close(
        restored.state_dict(), original.state_dict(), atol=0, rtol=0
    )
    assert not restored.training and not any(
        t.requires_grad for t in restored.parameters()
    )
    assert torch.equal(rng, torch.random.get_rng_state())
    steps, method = (None, None) if experiment == "exp_009" else (2, "heun")
    torch.testing.assert_close(
        restored.reconstruct_from_population(x, 4, steps, method, noise=z),
        original.reconstruct_from_population(x, 4, steps, method, noise=z),
        rtol=0,
        atol=0,
    )
    (folder / "best.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        load_model(folder)


def test_reject_shape_compatible_normalization_change(tmp_path):
    folder, _ = archive(tmp_path, "exp_010")
    file = folder / "config.yaml"
    cfg = load_config(file)
    del cfg["model"]["normalize_value_input"]
    save_effective_config(cfg, file)
    with pytest.raises(ValueError, match="Unexpected reconstruction"):
        load_model(folder)
