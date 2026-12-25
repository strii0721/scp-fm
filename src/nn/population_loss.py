"""Batched form of the EXP_019 population loss for variable cell counts."""

import torch


def encode(encoder, x, mask):
    keys, values = encoder.compute_keys_and_values(x)
    with torch.autocast(x.device.type, enabled=False):
        w = encoder.compute_kernel_weights(keys)
        weights = torch.cat((torch.ones_like(w[:, :, :1]), w), -1) * mask.unsqueeze(-1)
        lengths = mask.sum(1)[:, None, None]
        moments = torch.bmm(weights.transpose(1, 2), values.float()) / lengths
        return torch.cat((weights.sum(1).unsqueeze(-1) / lengths, moments), -1)


def masked_mmd(generated, target, mask, scales):
    """Compute one signed U-statistic per condition, then average conditions."""
    with torch.autocast(target.device.type, enabled=False):
        x, y = generated.float(), target.detach().float()
        n = mask.sum(1)
        torch._assert_async((n >= 2).all(), "MMD requires at least two real cells")
        pairs = n * (n - 1) // 2
        i, j = torch.triu_indices(y.size(1), y.size(1), 1, device=x.device)
        joint = mask[:, :, None] & mask[:, None, :]
        valid = mask[:, i] & mask[:, j]
        if scales is None:
            xx = torch.bmm(x, x.transpose(1, 2))
            yy = torch.bmm(y, y.transpose(1, 2))
            nx, ny = xx.diagonal(dim1=1, dim2=2), yy.diagonal(dim1=1, dim2=2)
            dxx = (nx[:, i] + nx[:, j] - 2 * xx[:, i, j]).clamp_min(0)
            dyy = (ny[:, i] + ny[:, j] - 2 * yy[:, i, j]).clamp_min(0)
            dxy = (
                nx[:, :, None] + ny[:, None, :] - 2 * torch.bmm(x, y.transpose(1, 2))
            ).clamp_min(0)
        else:
            dxx = torch.cdist(x, x).square()[:, i, j]
            dyy = torch.cdist(y, y).square()[:, i, j]
            dxy = torch.cdist(x, y).square()
        ordered = dyy.masked_fill(~valid, float("inf")).sort(dim=1).values
        low = ordered.gather(1, ((pairs - 1) // 2)[:, None])
        if scales is None:
            middle = (low + ordered.gather(1, (pairs // 2)[:, None])) * 0.5
            torch._assert_async((middle > 0).all(), "Zero median distance")
            inv = 0.5 / middle
        else:
            inv = (2 * low.clamp_min(1e-12) * scales[None, :] + 1e-12).reciprocal()

        def same(d):
            return (torch.exp(-d[:, None] * inv[:, :, None]) * valid[:, None]).sum(
                -1
            ) / pairs[:, None]

        cross = (torch.exp(-dxy[:, None] * inv[:, :, None, None]) * joint[:, None]).sum(
            (-1, -2)
        ) / n.square()[:, None]
        return (same(dxx) + same(dyy) - 2 * cross).mean()


def population_loss(model, block, generator, counts):
    pop, rows, device = block
    limit = pop.cfg["datasets"][pop.split]["chunk_size"]
    # Chunk validation to bound peak memory, retaining one equal vote per
    # condition. Training batches are always processed as one optimizer step.
    total = 0
    for offset in range(0, len(rows), limit):
        idx = rows[offset : offset + limit]
        if pop._device_x is not None:
            x = pop._device_x[idx.clamp_min(0)]
        else:
            x = torch.as_tensor(pop.x[idx.clip(min=0)], device=device)
        mask = torch.as_tensor(idx >= 0, device=device)
        noise = torch.randn(x.shape, generator=generator, device=device)
        z = encode(model.encoder, x, mask)
        generated = model.decoder(z, noise)
        total = total + len(idx) * masked_mmd(generated, x, mask, model.scales)
    return total / len(rows), model.encoder.orthogonality_loss()
