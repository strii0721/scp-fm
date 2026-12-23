"""Discrete ZINB quantiles without truncating the aggregate count column."""

import numpy as np
import torch
from scipy.special import betainc, betaincc

# Cache only the first few CDF jumps on the model device. The size of this
# table affects speed and temporary memory, never the largest possible count.
_TABLE_SIZE = 32


def _invert_beta(rows: np.ndarray) -> np.ndarray:
    """Find the first count whose CDF reaches u for tail or ambiguous entries."""
    u, pi, mu, theta = rows.T
    # Evaluate the incomplete beta in the smaller of the two NB probabilities.
    # This avoids rounding the success probability to 1 for large theta.
    swap = mu < theta
    x = np.minimum(mu, theta) / (mu + theta)
    # Compare survival probabilities in the extreme upper tail, where rounding
    # the CDF to 1 can change the answer by many integer counts.
    survival = (1 - u) < np.sqrt(np.finfo(np.float64).eps)
    complement = swap ^ survival

    def reaches(k: np.ndarray, indices: np.ndarray) -> np.ndarray:
        r = theta[indices]
        rev = swap[indices]
        a = np.where(rev, k + 1, r)
        b = np.where(rev, r, k + 1)
        t = x[indices]
        cc = complement[indices]
        prob = np.empty_like(t)
        betainc(a, b, t, where=~cc, out=prob)
        betaincc(a, b, t, where=cc, out=prob)
        if not np.isfinite(prob).all():
            raise FloatingPointError("Invalid negative binomial tail probability")
        p = pi[indices]
        mass = (1 - p) * prob
        target = u[indices]
        return np.where(survival[indices], mass <= 1 - target, p + mass >= target)

    # Initial bracket near the component mean. Keep doubling for heavier tails.
    # Beyond 2**53 float64 cannot distinguish consecutive integer counts.
    limit = 2**53 - 1
    lo = np.full(u.shape, -1, dtype=np.int64)
    hi = np.minimum(np.ceil(mu), limit).astype(np.int64)
    idx = np.arange(u.size)
    while idx.size:
        idx = idx[~reaches(hi[idx], idx)]
        if np.any(hi[idx] == limit):
            raise OverflowError("ZINB quantile exceeds consecutive float64 integers")
        lo[idx] = hi[idx]
        hi[idx] = np.minimum(hi[idx] * 2 + 1, limit)
    idx = np.flatnonzero(hi - lo > 1)
    while idx.size:
        mid = (hi[idx] + lo[idx]) // 2
        upper = reaches(mid, idx)
        hi[idx[upper]] = mid[upper]
        lo[idx[~upper]] = mid[~upper]
        idx = idx[hi[idx] - lo[idx] > 1]
    return hi


@torch.no_grad()
def quantile(
    u: torch.Tensor, pi: torch.Tensor, mu: torch.Tensor, theta: torch.Tensor
) -> torch.Tensor:
    """Return min{k >= 0 : F(k) >= u} as float64, with no count clipping.

    u has shape [batch, cells, genes]. The extra zero probabilities, component
    means and inverse dispersions each have shape [batch, genes]. At u=1 a
    nondegenerate negative binomial has no finite quantile.
    """
    if u.ndim != 3 or any(t.shape != u.shape[::2] for t in (pi, mu, theta)):
        raise ValueError("Expected u[B,N,D] and three parameter tensors [B,D]")
    if any(t.device != u.device for t in (pi, mu, theta)):
        raise ValueError("All inputs must be on the same device")
    pi, mu, theta = (v.double().reshape(-1) for v in (pi, mu, theta))
    batch, cells, genes = u.shape
    q = u.double().transpose(1, 2).contiguous().view(batch * genes, cells)
    valid = (
        (pi >= 0)
        & (pi <= 1)
        & (mu >= 0)
        & torch.isfinite(mu)
        & (theta > 0)
        & torch.isfinite(theta)
    )
    certain_zero = (pi == 1) | (mu == 0)
    probabilities = (q >= 0) & ((q < 1) | ((q == 1) & certain_zero[:, None]))
    if not (valid.all() & probabilities.all()):
        raise ValueError(
            "Invalid ZINB parameters or probability without finite quantile"
        )

    # NB(k) = NB(k-1) * ((theta + k - 1) / k) * mu / (mu + theta).
    k = torch.arange(1, _TABLE_SIZE, device=u.device, dtype=torch.float64)
    p0 = torch.exp(-theta * torch.log1p(mu / theta))
    ratio = (theta[:, None] + (k - 1)) / k * (mu / (mu + theta))[:, None]
    mass = torch.cat((p0[:, None], ratio), dim=1).cumprod(1)
    cdf = pi[:, None] + (1 - pi[:, None]) * mass.cumsum(1)
    count = torch.searchsorted(cdf, q, right=False)
    # Recheck both sides of a near tie independently of accumulated roundoff.
    tol = 8 * _TABLE_SIZE * torch.finfo(torch.float64).eps
    refine = count == _TABLE_SIZE
    refine |= (cdf.gather(1, count.clamp_max(_TABLE_SIZE - 1)) - q).abs() <= tol
    refine |= (cdf.gather(1, (count - 1).clamp_min(0)) - q).abs() <= tol
    i, j = torch.where(refine & (q > pi[:, None]) & ~certain_zero[:, None])
    if i.numel():
        rows = torch.stack((q[i, j], pi[i], mu[i], theta[i]), dim=1)
        exact = _invert_beta(rows.cpu().numpy())
        count[i, j] = torch.from_numpy(exact).to(u.device)
    return count.view(batch, genes, cells).transpose(1, 2).double().contiguous()
