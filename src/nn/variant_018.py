"""EXP_018: matched joint and independent count draws from one population encoding."""

import numpy as np
import torch
from torch import nn

from src.nn.pop_copula import CopulaDecoder
from src.nn.pop_encoder import PopulationEncoder
from src.preprocess.copula_basis import load_basis, prepare_basis


def prepare(cfg, data, device):
    """Compute the fixed control factor basis on CPU, before training any seed."""
    prepare_basis(cfg, data)


class CopulaModel(nn.Module):
    def __init__(self, cfg, basis):
        super().__init__()
        spec = cfg["variant"]
        self.monitor_seed = spec["monitor_seed"]
        self.test_seed = spec["test_seed"]
        gene_dim = cfg["preprocess"]["expected_genes"]
        c = cfg["model"]
        self.decoder = CopulaDecoder(gene_dim, {**c, "copula": spec["copula"]})
        self.decoder.bind(basis)
        self.encoder = PopulationEncoder(
            gene_dim,
            c["num_centers"],
            c["latent_dim"],
            c["enc_hidden_dim"],
            c["enc_layers"],
            use_fourier_features=c.get("use_fourier_features", False),
            fourier_dim=c.get("fourier_dim", 256),
            fourier_sigma=c.get("fourier_sigma", 1.0),
            normalize_keys=c.get("normalize_keys", False),
        )

    def losses(self, x, generator, counts=None):
        if counts is None or counts.shape != (*x.shape[:2], x.shape[-1] + 1):
            raise ValueError(
                "Expected matching raw counts including the remaining genes"
            )
        nll, dependence = self.decoder.loss_components(
            counts, self.encoder(x), generator
        )
        return nll + dependence, self.encoder.orthogonality_loss()

    @torch.no_grad()
    def generate(self, x, noise, stream):
        """Separate random streams for factors, residual noise and independent normals."""
        if noise is not None or not stream or stream[0] not in (0, 1):
            raise ValueError("EXP_018 requires its own monitoring or evaluation stream")
        base = self.test_seed if stream[0] else self.monitor_seed
        sequence = np.random.SeedSequence([base, *stream])
        generators = [
            torch.Generator(device=x.device).manual_seed(int(k))
            for k in sequence.generate_state(3, dtype=np.uint64)
        ]
        joint, independent = self.decoder.sample_pair(
            self.encoder(x), x.shape[1], generators
        )
        return {"pop": joint, "independent": independent}


def build(cfg, seed, device, data):
    return CopulaModel(cfg, load_basis(cfg, data)).to(device)
