"""Population batches encoded by a frozen epsilon model."""

import torch

from src.data.sc_fm.batches import PairedBatches
from src.nn.sc_fm.epsilon_flow import batched_codes, cell_features


class PopulationBatches(PairedBatches):
    def __init__(self, model, train, cfg, seed):
        x = torch.as_tensor(train.expression, device=model.device)
        self.h, self.values = cell_features(model, x, cfg["encoding"]["fit_block"])
        super().__init__(
            train,
            cfg,
            seed,
            size=model.capacity,
            device=model.device,
            encode=self._moments,
        )

    def _moments(self, indices):
        return batched_codes(self.h, self.values, indices)
