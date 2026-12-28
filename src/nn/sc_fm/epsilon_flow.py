"""Population velocity and terminal calibration on epsilon's three moment matrices."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.nn.pop_fm.epsilon.restore_blocks import BlockCode, PopFMBlocks
from src.nn.pop_fm.epsilon.spectral_population import Moments
from src.nn.sc_fm.secant_flow import SecantVelocityNet


def dense_code(model: PopFMBlocks, code: BlockCode):
    """Expand upper triangles to use each complete (R,T,B) as one flow state."""
    if code.model_id != model._id:
        raise ValueError("Wrong epsilon model")
    net = model._net
    m = code.moments
    return torch.cat(
        (net._full(m.gram), net._full(m.weighted), m.cross.double()), dim=1
    )


def as_code(model: PopFMBlocks, matrix, support_size):
    """Pack a predicted endpoint without accessing target expression or cell indices."""
    net = model._net
    side = model.capacity + 1
    pairs = (len(model.genes) + 1) // 2
    if (
        matrix.shape != (side, 2 * side + pairs)
        or not 0 < support_size <= model.capacity
    ):
        raise ValueError("Incompatible endpoint shape or size")
    r, t, b = matrix.split([side, side, pairs], dim=1)
    moments = Moments(
        b.new_empty(0, dtype=torch.float32),
        r[net.ix, net.iy].double(),
        t[net.ix, net.iy].double(),
        b.float().contiguous(),
    )
    return BlockCode(moments, model._id, support_size)


def constrain_velocity(raw):
    """Preserve symmetry, R[0,0]=1 and T[0,:]=R[1,:] throughout the flow.

    No ground-truth correction, projection onto target moments, or replacement
    of invalid predictions. Positive eigenmodes are selected by epsilon itself.
    """
    side = raw.shape[1]
    u, v, cross = raw.split([side, side, raw.shape[-1] - 2 * side], dim=2)
    dr = (u + u.transpose(1, 2)) * 0.5
    dt = (v + v.transpose(1, 2)) * 0.5
    dr[:, 0, 0] = 0
    dt[:, 0, :] = dr[:, 1, :]
    dt[:, :, 0] = dr[:, 1, :]
    return torch.cat((dr, dt, cross), dim=-1)


class EpsilonVelocity(nn.Module):
    """Fixed K562 CRISPRa context; conditions are unordered sets of one or two genes."""

    def __init__(self, width, genes, cfg):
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
            num_centers=width,  # one token per row, including the constant row
            latent_dim=2 * (width + 1) + (genes + 1) // 2,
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
        return constrain_velocity(raw.float())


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


@torch.no_grad()
def cell_features(model, expression, chunk_size):
    """Cache only frozen per-cell features for drawing fresh training populations."""
    net = model._net
    h, values = [], []
    for part in expression.split(chunk_size):
        proj = (net.project(part) / net.scale).float()
        h.append(F.pad(proj, (1, 0), value=1))
        padded = F.pad(part, (0, net.padding)) if net.padding else part
        leaves = net.tree.encode(padded)
        values.append(leaves.float() * (2 / (len(net.tree.centers) - 1)) - 1)
    return torch.cat(h), torch.cat(values)


def batched_codes(h, values, rows):
    """Same per-cell moment averages as BlockPopulation.encode, in float32 for training."""
    parts = h[rows]
    products = torch.cat((parts, parts * parts[:, :, 1:2], values[rows]), -1)
    return torch.bmm(parts.transpose(1, 2), products) / rows.shape[1]


@torch.no_grad()
def predict_endpoint(net, source, anchor, scale, features, ids):
    """Only a control matrix and target descriptors enter the velocity model."""
    p0 = ((source - anchor) / scale).float()[None].expand(len(ids), -1, -1)
    mask, descriptors = conditions(features, ids)
    t = p0.new_zeros(len(ids))
    velocity = net(p0, t, 1.0 + t, mask, descriptors)
    # Add to the exact fp64 R,T of the measured controls, preserving an identity flow.
    return source.unsqueeze(0) + scale * velocity.double()
