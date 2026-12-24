"""Select the Additive validation conditions before sampling Norman populations."""

import numpy as np

from src.data.norman import NormanSplit
from src.data.population_batches import PopulationBatches, population_loss

__all__ = ["NormanPopulations", "population_loss"]


class NormanPopulations(PopulationBatches):
    def __init__(self, data: NormanSplit, cfg, split):
        spec = cfg["preprocess"]
        # Mirror the Additive task for early stopping. All singles stay in training.
        doubles = sorted(k for k in data.train if "control" not in k.split("+"))
        rng = np.random.default_rng([spec["split_seed"], split])
        rng.shuffle(doubles)
        n = int(len(doubles) * spec["validation_fraction"])
        if not 0 < n < len(doubles):
            raise ValueError("Invalid number of validation conditions")
        validation = set(doubles[:n])
        super().__init__(
            data,
            cfg,
            split,
            {k: rows for k, rows in data.train.items() if k not in validation},
            {k: data.train[k] for k in validation},
        )
