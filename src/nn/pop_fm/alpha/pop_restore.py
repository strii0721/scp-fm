"""Restore a frozen Pop-FM or comparison model from a completed run."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.nn.pop_fm.alpha.pop_autoencoder import PopAutoencoder
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.config import load_config


def load_population(directory: str | Path, device: str | torch.device = "cpu") -> PopAutoencoder:
    """Load the matched encoder and decoder without the expression matrix or shared cache."""
    folder = Path(directory)
    cfg = load_config(folder / "config.yaml")
    done = json.loads((folder / "done.json").read_text())
    case, seed, method = done["job"]
    weights = folder / "best.pt"
    if (
        cfg["model"].get("version", 1) != 1
        or case not in cfg["cases"]
        or seed not in cfg["seeds"]
        or method not in cfg["methods"]
        or checksum(weights) != done["fit"]["weights_sha256"]
    ):
        raise ValueError(f"Invalid Pop-FM run in {folder}")
    state = torch.load(weights, weights_only=True, map_location="cpu")
    with torch.random.fork_rng(devices=[]):
        model = PopAutoencoder(cfg["preprocess"]["expected_genes"], cfg["model"], method)
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).to(device).eval()
