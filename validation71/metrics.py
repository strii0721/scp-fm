"""Exact definitions in Pop-FM/validation.md sections 1, 3 and 4.

Generic leading dimension indexes targets at a fixed platform and round.
All subtraction and summary statistics use double precision.
"""

import torch

FEATURES = ("mu", "zero", "plus", "cov", "depth")
SPECIFIC = ("mu", "cov")


def positive_spans(x):
    """Linear quantiles at (n_positive - 1)q, excluding sampling zeros."""
    p = (x > 0).sum(1)
    u = x.masked_fill(x <= 0, torch.inf).sort(1).values
    pos = (p[:, None] - 1).clamp_min(0) * x.new_tensor([0.1, 0.5, 0.9])[None, :, None]
    i, j = pos.floor().long(), pos.ceil().long()
    q = torch.lerp(u.gather(1, i), u.gather(1, j), pos - i)
    q = q.masked_fill(p[:, None] == 0, 0)
    return q.diff(dim=1).flatten(1)


class Features:
    def __init__(self, hvg, v, theta):
        self.hvg = hvg
        self.v = v
        self.theta = theta
        self.ij = torch.triu_indices(len(hvg), len(hvg), offset=1, device=v.device)

    def normalize(self, x):
        x = x.double()
        d = x.sum(-1)
        return torch.log1p(x * (1e4 / d[..., None])), d

    def __call__(self, x, normalized=None, project=True):
        if normalized is None:
            y, d = self.normalize(x)
        else:
            # Column permutations act only on normalized data. No implicit renormalisation.
            y = normalized
            d = None
        h = y[:, :, self.hvg]
        mu = y.mean(1)
        hc = h - h.mean(1, keepdim=True)
        cov = hc.mT @ hc / (h.shape[1] - 1)
        i, j = self.ij
        result = dict(
            mu=mu,
            zero=(y == 0).sum(1).double() / y.shape[1],
            plus=positive_spans(h),
            cov=cov[:, i, j],
            blank=(h.amax(1) == 0).double().mean(1),
            all_blank=(mu == 0).double().mean(1),
        )
        if d is not None:
            result["depth"] = d.log1p().sort(1).values
        if project:
            scores = y.float() @ self.v
            proj = (scores - scores.mean(1, keepdim=True)) @ self.theta.T
            result["cen"] = proj.sort(1).values.flatten(1)
        return result


def squared(u, v):
    return (u.double() - v.double()).square().mean(-1)


def cross_inner(x, y):
    """[c,j] = inner product of the two within-platform contrasts for c,j."""
    x = x.double()
    y = y.double()
    prod = (x - x[:1]) @ (y - y[:1]).T
    diag = prod.diagonal()
    return diag[:, None] + diag[None, :] - prod - prod.T


def ordered_contrast(g, y):
    """Ordered (c,j) errors: compare the wrong j with correct c on reference c."""
    prod = y.double() @ g.double().T
    norms = g.double().square().sum(1)
    cost = norms[None, :] - 2 * prod
    return (cost - cost.diagonal()[:, None]) / g.shape[-1]


def score(x, y, z, gen, other):
    """Return raw single-condition and ordered-pair estimates before averaging."""
    single = {}
    pairs = {}
    for k in FEATURES:
        if k not in gen:
            continue
        v = squared(z[k], x[k])
        gy = squared(gen[k], y[k])
        zy = squared(z[k], y[k])
        gx = squared(gen[k], x[k])
        xy = squared(x[k], y[k])
        single.update(
            {
                f"v_{k}": v,
                f"eY_{k}": gy - zy,
                f"E_{k}": gy - zy - v,
                f"eX_{k}": gx - v,
                f"dGY_{k}": gy.sqrt(),
                f"dGX_{k}": gx.sqrt(),
                f"dXY_{k}": xy.sqrt(),
                f"dZY_{k}": zy.sqrt(),
            }
        )
        if k in SPECIFIC:
            ref = ordered_contrast(x[k], other[k])
            s = ordered_contrast(gen[k], other[k])
            pairs.update({f"ref_{k}": ref, f"S_{k}": s})
    for name in ["blank", "all_blank"]:
        for key, src in (("G", gen), ("X", x), ("Y", y), ("Z", z)):
            single[name + "_" + key] = src[name]
    if "cen" in gen:
        for key, src in (("GY", gen), ("XY", x), ("ZY", z)):
            single["cen_" + key] = squared(src["cen"], y["cen"]).sqrt()
        single["cen_GX"] = squared(gen["cen"], x["cen"]).sqrt()
    return single, pairs


def m1_pairs(x, y):
    return {"J": cross_inner(x, y)}


def m1_dispersion(codes):
    out = {
        f"W{n}": (codes[f"w{n}_0"].double() - codes[f"w{n}_1"].double())
        .square()
        .sum(-1)
        for n in [64, 128]
    }
    out["dW"] = out["W128"] - out["W64"]
    return out
