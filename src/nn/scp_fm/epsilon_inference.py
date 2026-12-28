"""Prediction consumes only measured controls, target descriptors and training parameters."""

from __future__ import annotations

import numpy as np
import torch

from src.data.scp_fm.epsilon_cellflow import target_ids
from src.nn.sc_fm.epsilon_flow import as_code, dense_code, predict_endpoint


@torch.no_grad()
def control_state(codec, query):
    return dense_code(codec, codec.encode(query.controls, genes=codec.genes))


@torch.no_grad()
def predicted_leaves(
    codec, net, state, controls, labels, symbols, *, diagnostics=False
):
    """The same factorization, CDF grid, rounding and codebook as PopFMBlocks.reconstruct."""
    ids = target_ids(labels, symbols, codec.device)
    base = codec._net
    for i, label in enumerate(labels):
        endpoint = predict_endpoint(
            net,
            controls,
            state["anchor"],
            state["scale"],
            state["features"],
            ids[i : i + 1],
        )[0]
        code = as_code(codec, endpoint, codec.capacity)
        parts = base.recover(code.moments)
        leaves = base.support_leaves(parts, codec.capacity)
        if (
            not torch.isfinite(parts.scores).all()
            or not torch.isfinite(parts.probabilities).all()
        ):
            raise FloatingPointError(f"Nonfinite epsilon factorization for {label}")
        diag = {}
        if diagnostics:
            eig = torch.linalg.eigvalsh(endpoint[:, : codec.capacity + 1])
            score = parts.scores[:, codec.capacity :]
            diag = {
                "min_eig_r": eig.min().item(),
                "negative_modes": int(
                    (eig < -eig.max() * len(eig) * torch.finfo(eig.dtype).eps).sum()
                ),
                "positive_components": len(parts.probabilities),
                "ess": float(
                    parts.probabilities.sum().square()
                    / parts.probabilities.square().sum()
                ),
                "fraction_outside": float((score.abs() > 1).float().mean()),
                "relative_shift": float((endpoint - controls).norm() / controls.norm()),
            }
        yield label, leaves, diag


@torch.no_grad()
def validation_r2(codec, net, state, source, query, symbols, reference):
    """Score the expected decoded mean, before Monte Carlo resampling."""
    predictions = []
    for _, ids, _ in predicted_leaves(
        codec, net, state, source, query.targets, symbols
    ):
        values = codec._net.tree.centers[ids].reshape(len(ids), -1)[
            :, : len(codec.genes)
        ]
        predictions.append(values.mean(0, dtype=torch.float64))
    means = torch.stack(predictions).cpu().numpy()
    sst = np.square(reference - reference.mean(1, keepdims=True)).sum(1)
    if (sst <= 0).any() or means.shape != reference.shape:
        raise ValueError("Degenerate validation reference")
    scores = 1 - np.square(reference - means).sum(1) / sst
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite validation")
    return float(np.median(scores))
