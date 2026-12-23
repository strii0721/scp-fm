"""EXP_017. Compare negative binomial draws with the same decoder's count means."""

import numpy as np
import torch
from torch import nn

from src.nn.pop_encoder import PopulationEncoder
from src.nn.pop_nb import CountCellVAE


class CountAutoencoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg["model"]
        genes = cfg["preprocess"]["expected_genes"]
        self.decoder = CountCellVAE(genes, c)
        self.encoder = PopulationEncoder(
            genes,
            c["num_centers"],
            c["latent_dim"],
            c["enc_hidden_dim"],
            c["enc_layers"],
            use_fourier_features=c.get("use_fourier_features", False),
            fourier_dim=c.get("fourier_dim", 256),
            fourier_sigma=c.get("fourier_sigma", 1.0),
            normalize_keys=c.get("normalize_keys", False),
        )
        self.monitor_seed = cfg["variant"]["monitor_seed"]
        self.test_seed = cfg["variant"]["test_seed"]

    def losses(self, x, generator, counts=None):
        if counts is None:
            raise ValueError("EXP_017 requires raw counts from the same cells")
        nll, kl = self.decoder.loss_components(
            x, self.encoder(x), generator, counts=counts
        )
        return nll + kl, self.encoder.orthogonality_loss()

    @torch.no_grad()
    def generate(self, x, noise, stream):
        """Decode only from P and fresh random variates. No test depth or posterior."""
        if noise is not None or not stream or stream[0] not in (0, 1):
            raise ValueError("Expected an EXP_017 random stream without external noise")
        base = self.test_seed if stream[0] else self.monitor_seed
        sequence = np.random.SeedSequence([base, *stream])
        prior, depth, count = (
            torch.Generator(device=x.device).manual_seed(int(k))
            for k in sequence.generate_state(3, dtype=np.uint64)
        )
        z = torch.randn(
            *x.shape[:2], self.decoder.model_dim, device=x.device, generator=prior
        )
        sampled, mean = self.decoder.sample_pair(
            self.encoder(x), z, depth_rng=depth, count_rng=count
        )
        return {"pop": sampled, "mean": mean}


def build(cfg, seed, device, data):
    return CountAutoencoder(cfg).to(device)
