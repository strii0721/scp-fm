"""Target conditioning and distribution calibration independent of the chosen representation."""

import torch
from torch import nn

from src.nn.sc_fm.secant_flow import SecantVelocityNet


class TargetVelocity(nn.Module):
    """Step-conditioned flow on a matrix with unordered single or double targets."""

    def __init__(self, rows, columns, cfg):
        super().__init__()
        dim = cfg["model_dim"]
        self.gene = nn.Sequential(
            nn.LayerNorm(cfg["control_features"] + 1),
            nn.Linear(cfg["control_features"] + 1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.count = nn.Embedding(3, dim)
        self.field = SecantVelocityNet(
            num_centers=rows - 1,
            latent_dim=columns,
            model_dim=dim,
            num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"],
            mlp_ratio=cfg["mlp_ratio"],
            dropout=cfg["dropout"],
        )
        # The initial prediction is the control population.
        nn.init.zeros_(self.field.out_proj.weight)
        nn.init.zeros_(self.field.out_proj.bias)

    def forward(self, p, t, step, mask, features):
        tokens = self.gene(features) * mask[..., None]
        condition = tokens.sum(1) + self.count(mask.long().sum(1))
        raw = self.field(p, t, step, condition, tokens)
        return raw.float()


def conditions(gene_table, ids):
    """A -1 sentinel contributes no embedding; double perturbations are unordered."""
    return ids >= 0, gene_table[ids.clamp_min(0)]


def grouped_distances(x):
    """Squared Frobenius distances for all complete matrices within a condition."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        flat = x.float().flatten(start_dim=2)
        gram = torch.bmm(flat, flat.transpose(1, 2))
        norm = gram.diagonal(dim1=1, dim2=2)
        return (norm[:, :, None] + norm[:, None, :] - 2.0 * gram).clamp_min(0)


class EndpointMMD(nn.Module):
    """Signed U-statistic, fixed training-only bandwidths, no slot covariance term."""

    def __init__(self, median_sq, scales):
        super().__init__()
        if median_sq <= 0 or min(scales) <= 0:
            raise ValueError("Positive bandwidths required")
        self.register_buffer(
            "inverse",
            0.5 / (median_sq * torch.tensor(scales, dtype=torch.float32).square()),
        )

    def forward(self, pred, target):
        if pred.ndim != 4 or pred.shape != target.shape or pred.shape[1] < 2:
            raise ValueError("At least two complete populations per condition required")
        k = pred.shape[1]
        d2 = grouped_distances(torch.cat((pred, target), 1))
        kernel = torch.exp(-d2[..., None] * self.inverse).mean(-1)
        same = kernel[:, :k, :k] + kernel[:, k:, k:]
        off = same.sum((1, 2)) - same.diagonal(dim1=1, dim2=2).sum(1)
        return (off / (k * (k - 1)) - 2 * kernel[:, :k, k:].mean((1, 2))).mean()
