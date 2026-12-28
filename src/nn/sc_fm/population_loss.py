"""One observation per sampled population, separate comparisons per target."""

import torch


def squared(x, y):
    return (x.unsqueeze(-2) - y.unsqueeze(-3)).square().mean(-1)


def kernel_mmd(x, y, bandwidth=None):
    """U-estimated MMD squared. All distances divided by D in sqrt(D)-scaled units."""
    if x.ndim != 3 or x.shape != y.shape or x.shape[1] < 2:
        raise ValueError("Expected aligned conditions, replicates and coordinates")
    n = x.shape[1]

    def kernel(a, b):
        if bandwidth is None:
            return (a @ b.mT) / a.shape[-1]
        d = squared(a, b).unsqueeze(-1)
        return (-0.5 * d / bandwidth.square()).exp().mean(-1)

    def within(a):
        k = kernel(a, a)
        return (k.sum((-1, -2)) - k.diagonal(dim1=1, dim2=2).sum(-1)) / (n * (n - 1))

    return within(x) + within(y) - 2 * kernel(x, y).mean((-1, -2))


def energy(x, y):
    n = x.shape[1]
    if x.shape != y.shape or x.ndim != 3 or n < 2:
        raise ValueError("Inconsistent groups")

    def within(a):
        k = torch.cdist(a, a, compute_mode="donot_use_mm_for_euclid_dist")
        return (k.sum((-1, -2)) - k.diagonal(dim1=1, dim2=2).sum(-1)) / (n * (n - 1))

    return (
        2
        * torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist").mean((-1, -2))
        - within(x)
        - within(y)
    ) / x.shape[-1] ** 0.5


def cosine(a, b, parameters):
    p = list(parameters)

    def gradient(v):
        return torch.cat(
            [g.ravel() for g in torch.autograd.grad(v, p, retain_graph=True)]
        )

    x, y = gradient(a), gradient(b)
    nx, ny = float(x.norm()), float(y.norm())
    return [nx, ny, float(x @ y) / (nx * ny) if nx * ny > 0 else None]
