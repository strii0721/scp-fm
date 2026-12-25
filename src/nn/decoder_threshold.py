"""Group-conditioned threshold and positive scale for an existing MLP."""

import math

from torch import nn
from torch.nn import functional as F

from src.nn.decoder_adjustment import FixedPopulation


class Decoder(FixedPopulation):
    def __init__(self, joint):
        super().__init__(joint)
        self.threshold = nn.Linear(self.width, self.gene_dim)
        self.scale = nn.Linear(self.width, self.gene_dim)
        for module in (self.threshold, self.scale):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def emit(self, raw, h):
        shift = self.threshold(h)
        gain = F.softplus(self.scale(h)) / math.log(2.0)
        return F.relu(raw - shift[:, None, :]) * gain[:, None, :]
