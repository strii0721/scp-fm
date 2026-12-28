"""Population velocity and terminal calibration on epsilon's three moment matrices."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.nn.pop_fm.epsilon.restore_blocks import BlockCode, PopFMBlocks
from src.nn.pop_fm.epsilon.spectral_population import Moments
from src.nn.sc_fm.target_flow import EndpointMMD as EndpointMMD
from src.nn.sc_fm.target_flow import (
    TargetVelocity,
    conditions,
)
from src.nn.sc_fm.target_flow import grouped_distances as grouped_distances


def dense_code(model: PopFMBlocks, code: BlockCode):
    """Expand upper triangles to use each complete (R,T,B) as one flow state."""
    if code.model_id != model._id:
        raise ValueError("Wrong epsilon model")
    net = model._net
    m = code.moments
    return torch.cat((net._full(m.gram), net._full(m.weighted), m.cross.double()), dim=1)


def as_code(model: PopFMBlocks, matrix, support_size):
    """Pack a predicted endpoint without accessing target expression or cell indices."""
    net = model._net
    side = model.capacity + 1
    pairs = (len(model.genes) + 1) // 2
    if matrix.shape != (side, 2 * side + pairs) or not 0 < support_size <= model.capacity:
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


class EpsilonVelocity(TargetVelocity):
    """Use the same state dictionary as the original epsilon checkpoints."""

    def __init__(self, width, genes, cfg):
        side = width + 1
        super().__init__(side, 2 * side + (genes + 1) // 2, cfg)

    def forward(self, p, t, step, mask, features):
        return constrain_velocity(super().forward(p, t, step, mask, features))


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
