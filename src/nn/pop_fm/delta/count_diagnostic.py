"""Continuous code and a separate, explicitly privileged diagnostic for delta."""
import torch


def continuous(x):
    return torch.cat([x.double().mean(1), (x>0).double().mean(1)], dim=1)


def canonical(x):
    # Only equal-depth rows need lexicographic tie breaking, by numeric gene values.
    depths = x.sum(1)
    order = torch.argsort(depths, stable=True)
    dup = (depths[order].diff() == 0).nonzero().flatten().cpu().tolist()
    k = 0
    while k < len(dup):
        start = end = dup[k]
        k += 1
        while k < len(dup) and dup[k] == end + 1:
            end = dup[k]
            k += 1
        ids = order[start:end+2]
        group = x[ids]
        active = (group[1:] != group[:1]).any(0)
        keys = group[:, active].cpu().tolist()
        order[start:end+2] = ids[sorted(range(len(ids)), key=keys.__getitem__)]
    return x[order]


def decompose(canon):
    """Return Z and the extra bits/counts only. Z does not contain the mask."""
    n = canon.shape[1]
    mask = canon > 0
    prior = mask & (mask.flip(1).int().cumsum(1).flip(1) > 1)
    z = continuous(canon)
    return z, (n, mask[:, :-1].clone(), canon[prior])


def reassemble(z, record):
    n, bits, positives = record
    total, detected = (z*n).round().long().chunk(2, -1)
    last_bit = detected - bits.sum(1)
    if not ((last_bit==0)|(last_bit==1)).all():
        raise ValueError('Invalid last bit')
    mask = torch.cat((bits, last_bit[:, None].bool()), 1)
    prior = mask & (mask.flip(1).int().cumsum(1).flip(1) > 1)
    result = torch.zeros_like(mask, dtype=positives.dtype)
    result[prior] = positives
    remaining = total-result.long().sum(1)
    if not ((remaining>0)==(detected>0)).all() or (remaining<0).any():
        raise ValueError('Invalid residual')
    return result + (mask & ~prior) * remaining[:, None].to(result.dtype)


def diagnostic(canon, n, seed):
    """Permitted for the reconstruction control only. Never a formal Z-only decoder."""
    z, record = decompose(canon)
    support = reassemble(z, record)
    if not torch.equal(support, canon):
        raise ValueError('Reassembled counts differ from the canonical matrix')
    rng = torch.Generator(device=z.device).manual_seed(int(seed))
    rows = torch.randint(support.size(1), (n,), device=z.device, generator=rng)
    return support[:, rows], record[-1].numel()
