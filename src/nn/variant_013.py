"""EXP_013. Decode single cells from the learned population with a conditional VAE."""

import numpy as np
import torch
from torch import nn

from src.nn.pop_cvae import ConditionalCellVAE
from src.nn.pop_encoder import PopulationEncoder


class PopulationCVAE(nn.Module):
    def __init__(self, gene_dim, model, spec):
        super().__init__()
        self.generation_seeds = spec["generation_seeds"]
        if len(self.generation_seeds) != 2 or len(set(self.generation_seeds)) != 2:
            raise ValueError("Expected distinct validation and test generation seeds")
        self.decoder = ConditionalCellVAE(gene_dim, model)
        self.encoder = PopulationEncoder(
            gene_dim,
            model["num_centers"],
            model["latent_dim"],
            model["enc_hidden_dim"],
            model["enc_layers"],
            use_fourier_features=model.get("use_fourier_features", False),
            fourier_dim=model.get("fourier_dim", 256),
            fourier_sigma=model.get("fourier_sigma", 1.0),
            normalize_keys=model.get("normalize_keys", False),
        )

    def losses(self, x, generator, counts=None):
        # Validation loss reuses the fixed posterior noise from the training driver.
        nll, kl = self.decoder.loss_components(x, self.encoder(x), generator)
        return nll + kl, self.encoder.orthogonality_loss()

    @torch.no_grad()
    def generate(self, x, noise, stream):
        if noise is not None:
            raise ValueError(
                "EXP_013 uses its own latent vectors, not gene-space noise"
            )
        if not stream or stream[0] not in (0, 1):
            raise ValueError("Expected a validation or test stream")
        key = [self.generation_seeds[stream[0]], *stream[1:]]
        prior, detection, gamma = (np.random.default_rng([*key, i]) for i in range(3))
        z = prior.standard_normal(
            (*x.shape[:2], self.decoder.model_dim), dtype=np.float32
        )
        generated = self.decoder.sample(
            self.encoder(x),
            torch.from_numpy(z).to(x.device),
            detection_rng=detection,
            gamma_rng=gamma,
        )
        return {"pop": generated}


def build(cfg, seed, device, data):
    return PopulationCVAE(
        cfg["preprocess"]["expected_genes"], cfg["model"], cfg["variant"]
    ).to(device)
