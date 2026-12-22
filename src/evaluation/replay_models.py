"""Load the four archived reconstruction models for scoring without training."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.nn.mlp_decoder import FrozenPopulationMLP
from src.nn.pop_autoencoder import PopAutoencoder
from src.nn.pop_restore import load_population
from src.nn.pop_v2 import PopulationV2
from src.nn.pop_v2_restore import load_population_v2
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config


def _load_mlp(folder, cfg, done, device):
    """The EXP_009 checkpoint contains both its frozen encoder and the trained MLP."""
    weights = folder / "best.pt"
    if (
        cfg["frozen"]["source"] != "exp_002"
        or checksum(weights) != done["fit"]["weights_sha256"]
    ):
        raise ValueError(f"Invalid frozen-encoder run in {folder}")
    state = torch.load(weights, weights_only=True, map_location="cpu")
    genes = cfg["preprocess"]["expected_genes"]
    with torch.random.fork_rng(devices=[]):
        with torch.device("meta"):
            encoder = PopAutoencoder(genes, cfg["model"]).encoder
        result = FrozenPopulationMLP(
            encoder.to_empty(device="cpu"), genes, cfg["model"], cfg["mlp"]
        )
    result.load_state_dict(state, strict=True)
    return result.requires_grad_(False).to(device).eval()


def load_model(
    folder: str | Path, device: str | torch.device = "cpu"
) -> PopAutoencoder | PopulationV2 | FrozenPopulationMLP:
    """Use the saved model configuration, including options not encoded in tensor shapes."""
    folder = Path(folder)
    cfg = load_config(folder / "config.yaml")
    done = json.loads((folder / "done.json").read_text())
    experiment = cfg["runtime"]["exp_name"]
    case, seed, method = done["job"]
    if (
        experiment not in {"exp_002", "exp_006", "exp_009", "exp_010"}
        or folder.parent.parent.name != experiment
        or folder.name != f"{case}_{method}_{seed}"
        or method != "pop"
        or cfg["methods"] != [method]
        or case not in cfg["cases"]
        or seed not in cfg["seeds"]
        or done["revision"] != done["fit"]["revision"]
        or cfg["model"].get("version", 1) != (2 if experiment == "exp_006" else 1)
        or cfg["model"].get("normalize_value_input", True)
        is not (experiment != "exp_010")
        or ("frozen" in cfg) != (experiment == "exp_009")
    ):
        raise ValueError(f"Unexpected reconstruction model or job in {folder}")
    if experiment == "exp_006":
        model = load_population_v2(folder, device)
    elif experiment == "exp_009":
        model = _load_mlp(folder, cfg, done, device)
    else:
        model = load_population(folder, device)
    for part in ("encoder", "decoder"):
        if (
            sum(p.numel() for p in getattr(model, part).parameters())
            != done[f"{part}_parameters"]
        ):
            raise ValueError(f"Unexpected {part} parameter count in {folder}")
    return model
