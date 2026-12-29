"""Reference integration and error accounting for average velocity fields."""

import copy

import torch


def rk4(net, x, c, steps):
    if steps < 1:
        raise ValueError("Expected positive step count")
    zero = x.new_zeros(len(x), 1)

    def v(y, t):
        return net(y, zero + t, zero, c)

    a = x
    for i in range(steps):
        mid = (i + 0.5) / steps
        k1 = v(a, i / steps)
        k2 = v(a + k1 / (2 * steps), mid)
        k3 = v(a + k2 / (2 * steps), mid)
        k4 = v(a + k3 / steps, (i + 1) / steps)
        a = a + (k1 + 2 * k2 + 2 * k3 + k4) / (6 * steps)
    return a


def rms(y, x):
    return (x - y).square().mean(-1).sqrt()


@torch.no_grad()
def refine(net, source, conditions, tol=1e-6):
    """Double precision, a common deterministic starting tensor and step halving."""
    model = copy.deepcopy(net).double().eval()
    x = source.double()
    c = conditions.double()
    q = rk4(model, x, c, 16)
    y = rk4(model, x, c, 32)
    initial = rms(q, y)
    for n in [64, 128, 256]:
        old = y
        y = rk4(model, x, c, n)
        error = rms(old, y)
        if float(error.max()) <= tol:
            break
    if not torch.isfinite(error).all() or float(error.max()) > tol:
        raise ArithmeticError("The reference trajectory is unresolved")
    return y, initial, error, n


@torch.no_grad()
def deviation(net, x, c):
    y, start, end, n = refine(net, x, c)
    e = []
    for name, k in [
        ("tangent", 1),
        ("one", 1),
        ("secant", 4),
        ("mid", 16),
        ("mid", 32),
    ]:
        e.append(rms(net.integrate(x, c, name, k).double(), y))
    return torch.stack([start, end, *e, rms(y, x.double())], -1), n
