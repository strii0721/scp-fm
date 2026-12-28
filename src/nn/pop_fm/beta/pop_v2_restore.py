"""Restore a frozen v2 model from one verified run, without the training data or cache."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.nn.pop_fm.beta.pop_v2 import PopulationV2
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.config import load_config


def load_population_v2(directory: str | Path, device: str | torch.device = "cpu") -> PopulationV2:
    """Load the encoder, scaling coefficients, train-only statistics and matching decoder."""
    folder = Path(directory)
    cfg = load_config(folder / "config.yaml")
    done = json.loads((folder / "done.json").read_text())
    model = cfg["model"]
    case, seed, method = done["job"]
    if (
        model.get("version") != 2
        or case not in cfg["cases"]
        or seed not in cfg["seeds"]
        or method not in cfg["methods"]
        or checksum(folder / "best.pt") != done["fit"]["weights_sha256"]
    ):
        raise ValueError(f"Invalid v2 run in {folder}")
    state = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    means = state["decoder.marginal.means"]
    genes = means.shape[1]
    # These tensors initialize the appropriate buffer shapes. Strict loading
    # replaces all of them with the exact saved state, including knot increments.
    features = {
        "components": state["components"],
        "variances": state["std"].square(),
        "means": means,
        "positive": state["decoder.marginal.positive"],
        "knots": state["decoder.marginal.increments"]
        .view(*means.shape, model["quantile_segments"])
        .cumsum(2),
        "selected": state["decoder.marginal.selected"],
    }
    if method == "pop":
        features["basis"] = state["encoder.basis"]
    if not torch.equal(state["encoder.scale"], state["decoder.scale"]):
        raise ValueError("Encoder and decoder scales disagree")
    with torch.random.fork_rng(devices=[]):
        result = PopulationV2(genes, model, method, features)
    result.load_state_dict(state, strict=True)
    return result.requires_grad_(False).to(device).eval()
