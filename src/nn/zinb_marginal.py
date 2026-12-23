"""PopPert's moment estimates and Monte Carlo marginal objective for EXP_018."""

from __future__ import annotations

import torch
import torch.nn.functional as F

Parameters = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@torch.no_grad()
def fit_zinb(counts: torch.Tensor, spec: dict) -> Parameters:
    """Fit each population and column separately following PopPert's ZINBFitter.

    The author uses the *observed* zero fraction for the extra-zero component,
    then computes the moments of positive observations only (sample variance).
    """
    if counts.ndim != 3:
        raise ValueError("Expected [population, cell, column] counts")
    batch, n, columns = counts.shape
    if n == 0:
        return tuple(
            torch.ones((batch, columns), dtype=torch.float32, device=counts.device)
            for _ in range(3)
        )
    # Raw counts, particularly in the last column, can have large sums of squares.
    # Match the float64 moment calculation and float32 results of the fitted targets.
    x = counts.double()
    positive = x > 0
    k = positive.sum(dim=1, dtype=x.dtype)
    pi = (n - k) / n
    mu = x.sum(dim=1) / k.clamp_min(1)
    ss = (x - mu.unsqueeze(1)).square().masked_fill_(~positive, 0).sum(dim=1)
    variance = ss / (k - 1).clamp_min(1)
    theta = mu.square() / (variance - mu).clamp_min(spec["fit_epsilon"])
    theta = theta.clamp(spec["min_theta"], spec["max_theta"])
    fallback = k < spec["min_samples"]
    # A nonempty positive integer sample already has mean >= 1.
    return (
        pi.float(),
        mu.masked_fill(fallback, 1).float(),
        theta.masked_fill(fallback, 1).float(),
    )


@torch.no_grad()
def sample_target(
    target: Parameters, generator: torch.Generator, spec: dict
) -> torch.Tensor:
    """Draw [population, column, sample] integer-valued targets on the fit device."""
    pi, mu, theta = (t.float() for t in target)
    shape = (*mu.shape, spec.get("n_samples", 256))
    floor = spec["probability_floor"]
    prob = (mu / (theta + mu + spec["sampling_epsilon"])).clamp(floor, 1 - floor)
    # Equivalent to NegativeBinomial(total_count=theta, probs=prob).sample().
    # Its public sample() does not accept a generator for the Gamma noise.
    gamma = torch._standard_gamma(
        theta.unsqueeze(-1).expand(shape), generator=generator
    )
    gamma.mul_((prob / (1 - prob)).unsqueeze(-1))
    # A dense mask avoids synchronizing the host or indexing dynamically on CUDA.
    limit = spec["sample_max"]
    rates = torch.where(
        (theta > spec["poisson_threshold"]).unsqueeze(-1),
        mu.clamp(0, limit).unsqueeze(-1),
        gamma,
    )
    counts = torch.poisson(rates, generator=generator).clamp_(0, limit)
    uniform = torch.rand(shape, generator=generator, device=mu.device, dtype=mu.dtype)
    return counts.masked_fill_(uniform < pi.unsqueeze(-1), 0)


def _log_mass(prob: torch.Tensor) -> torch.Tensor:
    """Respect zero mass without evaluating log(0) in the backward pass."""
    absent = prob == 0
    return prob.masked_fill(absent, 1).log().masked_fill(absent, -torch.inf)


def _column_nll(
    prediction: Parameters, x: torch.Tensor, threshold: float
) -> torch.Tensor:
    """Average over samples before broadcasting terms invariant to the sampled count."""
    pi, mu, theta = prediction
    nonzero = (x > 0).to(x.dtype).mean(dim=-1)
    xbar = x.mean(dim=-1)
    log_mu = mu.log()
    log_odds = log_mu - theta.log()
    log_nb_zero = -theta * F.softplus(log_odds)
    log_keep = _log_mass(1 - pi)
    # P(0) combines structural zeros with zeros from the NB component.
    log_zero = torch.logaddexp(_log_mass(pi), log_keep + log_nb_zero)
    # As in PopPert, only positive-count terms use a Poisson approximation for
    # large dispersions. The zero term above still uses the exact NB mass.
    large = theta > threshold
    r = theta.masked_fill(large, 1)
    # log Gamma(r+x) - log Gamma(r) vanishes at x=0.
    delta = torch.lgamma(x + r.unsqueeze(-1)) - torch.lgamma(r).unsqueeze(-1)
    log_nb = delta.mean(dim=-1) + nonzero * log_nb_zero - xbar * F.softplus(-log_odds)
    log_pois = xbar * log_mu - nonzero * mu
    log_factorial = torch.lgamma(x + 1).mean(dim=-1)
    log_positive = (
        nonzero * log_keep.masked_fill(nonzero == 0, 0)
        + torch.where(large, log_pois, log_nb)
        - log_factorial
    )
    return -((1 - nonzero) * log_zero + log_positive)


def marginal_nll(
    prediction: Parameters, target: Parameters, generator: torch.Generator, spec: dict
) -> torch.Tensor:
    """Estimate the mean negative log likelihood over cells, columns and groups."""
    shape = prediction[0].shape
    if len(shape) != 2 or any(t.shape != shape for t in (*prediction, *target)):
        raise ValueError("Expected matched [population, column] ZINB parameters")
    with torch.autocast(prediction[0].device.type, enabled=False):
        x = sample_target(target, generator, spec)
        threshold = spec["poisson_threshold"]
        # Counts in the last, aggregated column can be very large. Use double
        # precision there to avoid cancellation between the log-gamma terms.
        sizes = (shape[-1] - 1, 1)
        shared, other = x.split(sizes, dim=1)
        genes, aggregate = zip(
            *(v.float().split(sizes, dim=1) for v in prediction), strict=True
        )
        first = _column_nll(genes, shared, threshold)
        last = _column_nll(
            tuple(v.double() for v in aggregate), other.double(), threshold
        )
        return (first.sum(dim=1) + last.squeeze(1).float()).mean() / shape[-1]
