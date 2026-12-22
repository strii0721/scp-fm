"""EXP_001. Retrieve an independent sample of the same held-out perturbation."""

from __future__ import annotations

import numpy as np
import torch

from src.data.pop_dataset import sampling_plan
from src.utils.io import atomic_json_save


def distance_matrix(x, y):
    """Squared Frobenius distances, shape [round, query, candidate]."""
    if x.shape != y.shape or x.ndim != 3 or x.shape[1] < 2:
        raise ValueError("Need matched rounds and at least two candidate conditions")
    return (x.double().unsqueeze(2) - y.double().unsqueeze(1)).square().sum(-1)


def nearest_weights(distances):
    """Fractional credit for all exact minima, independently for each query."""
    d = np.asarray(distances)
    if d.ndim < 2 or d.shape[-2] != d.shape[-1] or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Invalid retrieval distances")
    closest = d == d.min(axis=-1, keepdims=True)
    return closest / closest.sum(axis=-1, keepdims=True)


def encode_pairs(encoder, line, ids, sizes, device):
    """Use nested prefixes of the same input and evaluation draws at every size."""
    samples = line.x[ids.reshape(2 * ids.shape[1], -1)]
    x = torch.from_numpy(samples).to(device)
    return {n: encoder(x[:, :n]).flatten(1).chunk(2) for n in sizes}


@torch.inference_mode()
def evaluate(encoder, data, cfg, dest, device):
    """Keep each full distance matrix so all tie scores can be recomputed."""
    encoder.eval()
    ev = cfg["evaluation"]
    plans = {
        (line.name, label): (key, ids) for _, line, label, key, ids in sampling_plan(data, cfg)
    }
    rows = []
    for line in data.lines:
        labels = sorted(set(line.test) - {line.control})
        for start in range(0, ev["repeats"], ev["batch_size"]):
            section = slice(start, start + ev["batch_size"])
            pairs = [
                encode_pairs(
                    encoder, line, plans[line.name, label][1][:, section], ev["sizes"], device
                )
                for label in labels
            ]
            for n in ev["sizes"]:
                x, y = (torch.stack([p[n][side] for p in pairs], dim=1) for side in range(2))
                distances = distance_matrix(x, y).cpu().numpy()
                hits = nearest_weights(distances).diagonal(axis1=1, axis2=2)
                for r, (matrix, scores) in enumerate(zip(distances, hits), start):
                    rows.append(
                        {
                            "line": line.name,
                            "labels": labels,
                            "repeat": r,
                            "cells": n,
                            "distances": matrix.tolist(),
                            "hits": scores.tolist(),
                        }
                    )
        print(f"{data.case} {line.name}: {len(labels)} perturbations scored", flush=True)
    np.savez_compressed(dest / "draws.npz", **dict(plans.values()))
    atomic_json_save(rows, dest / "scores.json")
