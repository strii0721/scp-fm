"""Single-row SC-FM with gene means as population coordinates."""

import torch

from src.data.sc_fm.batches import PairedBatches
from src.data.scp_fm.epsilon_cellflow import target_ids
from src.nn.sc_fm.target_flow import conditions


def mean_batches(train, cfg, rng, device):
    expression = torch.as_tensor(train.expression, device=device)

    def mean(indices):
        return expression[indices].mean(1, keepdim=True)

    return PairedBatches(train, cfg, rng, size=cfg["train"]["cells"], device=device, encode=mean)


def integrate(net, p, mask, features, steps):
    """One unit secant if steps is None; otherwise Heun on the instantaneous branch."""
    t = p.new_zeros(len(p))
    if steps is None:
        return p + net(p, t, torch.ones_like(t), mask, features)
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("Positive step count required")
    dt = 1.0 / steps
    zero = torch.zeros_like(t)
    for j in range(steps):
        v1 = net(p, t.fill_(j * dt), zero, mask, features)
        v2 = net(p + v1 * dt, t.fill_((j + 1) * dt), zero, mask, features)
        p = p + 0.5 * dt * (v1 + v2)
    return p


@torch.no_grad()
def predict(net, query, symbols, state, *, steps=None):
    table = state["features"]
    keys = target_ids(query.targets, symbols, table.device)
    control = torch.as_tensor(query.controls, device=table.device).double().mean(0)
    initial = ((control - state["anchor"].double()) / state["scale"]).float()
    p = initial[None].expand(len(keys), -1, -1)
    endpoint = integrate(net, p, *conditions(table, keys), steps)
    # Add the predicted change to the exact held-out control mean.
    out = control + (endpoint - p).double()[:, 0] * state["scale"]
    if not torch.isfinite(out).all():
        raise FloatingPointError("Non-finite predicted mean")
    return out.cpu().numpy()
