"""Use the per-cell spacing of non-log normalized measurements."""

import torch

from src.evaluation.block_accuracy import evaluate_accuracy, report
from src.nn.restore_blocks import frozen_model

__all__ = ["evaluate", "report"]


def calibrate(y):
    """Estimate the unit using only the decoded positive expression values."""
    if y.ndim != 2 or not torch.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid measured scale")
    a = torch.expm1(y.double())
    present = a > 0
    start = a.masked_fill(~present, torch.inf).amin(1, keepdim=True)
    estimate = (a / start).round().clamp_min(1.0)
    scale = torch.nanquantile(
        (a / estimate).masked_fill(~present, torch.nan), 0.5, dim=1, keepdim=True
    )
    scale = torch.where(present.any(1, keepdim=True), scale, torch.ones_like(scale))
    counts = (a / scale).round().clamp_min(1.0)
    return torch.log1p(counts * scale).masked_fill(~present, 0).to(y.dtype)


def evaluate(cfg, data, models, li, home, device):
    net = frozen_model(cfg, data, device)
    return evaluate_accuracy(cfg, data, net, li, home, device, correct=calibrate)
