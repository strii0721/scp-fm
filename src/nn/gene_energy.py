"""Per-gene empirical energy distance in O(n log n), including all self pairs."""

import torch


def penalty(generated, target):
    if generated.ndim != 3 or generated.shape != target.shape or not generated.shape[1]:
        raise ValueError("Need equal non-empty populations")
    n = generated.shape[1]
    # Twice the integral of the squared difference of the empirical CDFs.
    # Each sorted knot adds one observation from one group. Equal knots
    # contribute zero width. Sorting never imposes a cell correspondence.
    values = (
        torch.cat((generated.float(), target.detach().float()), dim=1)
        .transpose(1, 2)
        .contiguous()
    )
    points, order = torch.sort(values, dim=2)
    imbalance = ((order < n).float().mul_(2).sub_(1)).cumsum(2)
    widths = points[:, :, 1:] - points[:, :, :-1]
    distance = (imbalance[:, :, :-1].square() * widths).sum(2)
    return distance.mean() * (2.0 / (n * n))
