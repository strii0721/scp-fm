"""Retain one learned projection per two expression dimensions."""

from src.evaluation.pop_fm.epsilon.spectral_reconstruction import (
    evaluate_spectral,
    report,
)

__all__ = ["evaluate", "report"]


def dimension(genes, width, bins, budget):
    if genes // 2 < width:
        raise ValueError("Too few genes to span the key dimensions")
    return genes // 2


def evaluate(cfg, data, models, li, home, device):
    return evaluate_spectral(cfg, data, models, li, home, device, dimension)
