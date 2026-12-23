"""Fit one shared Gaussian factor basis from the training controls only."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh

from src.cli.preprocess import code_id, exclusive
from src.nn.normal_scores import normal_scores, pit_noise
from src.nn.zinb_marginal import fit_zinb
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


def fit_controls(counts, spec):
    """Estimate the correlation eigenvectors and residuals of pooled control scores."""
    if counts.ndim != 2 or counts.shape[0] < 2 or np.any(counts < 0):
        raise ValueError("Expected at least two control rows of nonnegative counts")
    rank = spec["rank"]
    if not 1 <= rank < min(counts.shape):
        raise ValueError("Invalid copula rank")
    x = torch.as_tensor(counts, dtype=torch.float32).unsqueeze(0)
    eps = spec["fit_epsilon"]
    fitted = fit_zinb(x, spec)
    noise = pit_noise(*x.shape[1:], spec["pit_seed"], x.device)
    z = normal_scores(x, fitted, noise)[0].double().numpy()
    del x, noise
    center, scale = z.mean(0), z.std(0, ddof=1).clip(min=eps)
    z -= center
    z /= scale
    corr = z.T @ z / (z.shape[0] - 1)
    d = corr.shape[0]
    vals, rotation = eigh(corr, subset_by_index=(d - rank, d - 1))
    if not np.allclose(corr @ rotation, rotation * vals, atol=1e-7):
        raise ValueError("Control eigenspace verification failed")
    # Resolve arbitrary eigenvector signs so fixed normal draws stay reproducible.
    pivot = rotation[np.argmax(abs(rotation), axis=0), np.arange(rank)]
    rotation *= np.sign(pivot)
    z -= (z @ rotation) @ rotation.T
    psi = z.var(0).clip(min=eps)
    residual = (rotation**2).T @ psi
    result = {
        "rotation": rotation,
        "center": center,
        "scale": scale,
        "psi": psi,
        "residual": residual.clip(min=eps),
        "eigenvalues": vals,
    }
    return {key: value.astype(np.float32) for key, value in result.items()}


def _folder(cfg):
    return Path(cfg["runtime"]["output_root"]) / cfg["runtime"]["exp_name"] / "controls"


def _controls(cfg, data):
    rows = {}
    columns = cfg["preprocess"]["expected_genes"] + 1
    for line in data.lines:
        ids = np.asarray(line.fit[line.control])
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or not ids.size
            or ids.min() < 0
            or ids.max() >= len(line.counts)
            or len(np.unique(ids)) != len(ids)
            or line.counts.shape[1] != columns
            or line.name in rows
        ):
            raise ValueError(f"Invalid training control rows for {line.name}")
        rows[line.name] = ids
    return rows


def _settings(cfg, data, rows):
    return {
        "dataset": data.data_id,
        "counts": cfg["variant"]["counts_id"],
        "copula": cfg["variant"]["copula"],
        "code": code_id(
            "preprocess/copula_basis.py", "nn/normal_scores.py", "nn/zinb_marginal.py"
        ),
        "controls": [
            {
                "line": name,
                "size": len(ids),
                "row_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
            }
            for name, ids in rows.items()
        ],
    }


def load_basis(cfg, data):
    folder = _folder(cfg)
    metadata = json.loads((folder / "manifest.json").read_text())
    path = folder / "basis.npz"
    if (
        metadata["settings"] != _settings(cfg, data, _controls(cfg, data))
        or checksum(path) != metadata["sha256"]
    ):
        raise ValueError("Unexpected EXP_018 control basis")
    with np.load(path) as archive:
        return dict(archive)


def prepare_basis(cfg, data):
    """Fit once before the seed runs. Never read non-controls or validation rows."""
    dest = _folder(cfg)
    with exclusive(dest.parent / ".controls.lock"):
        if dest.exists():
            load_basis(cfg, data)
            return
        rows = _controls(cfg, data)
        pooled = np.concatenate([line.counts[rows[line.name]] for line in data.lines])
        print(f"Fitting EXP_018 controls {pooled.shape}", flush=True)
        basis = fit_controls(pooled, cfg["variant"]["copula"])
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)
            path = stage / "basis.npz"
            np.savez(path, **basis)
            metadata = {
                "settings": _settings(cfg, data, rows),
                "sha256": checksum(path),
            }
            atomic_json_save(metadata, stage / "manifest.json")
            stage.rename(dest)
