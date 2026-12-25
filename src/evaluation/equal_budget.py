"""Keep all moment arrays within the grouped model's byte budget."""

from src.evaluation.spectral_reconstruction import evaluate_spectral, report
from src.nn.spectral_population import packed_size

__all__ = ["evaluate", "report"]


def dimension(genes, width, bins, budget):
    base = packed_size(genes, bins, width, width)
    if budget < base:
        raise ValueError("Insufficient storage for both symmetric moments")
    return min(genes, width + (budget - base) // (width + 1))


def evaluate(cfg, data, models, li, home, device):
    return evaluate_spectral(cfg, data, models, li, home, device, dimension)
