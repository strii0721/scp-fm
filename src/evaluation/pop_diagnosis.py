"""Paired full-input inference, gene-level distributions and rank tests."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr
from scipy.stats import false_discovery_control


def save_rows(path: Path, rows):
    if not rows:
        raise ValueError("Empty result table")
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        dst = csv.DictWriter(f, fieldnames=rows[0])
        dst.writeheader()
        dst.writerows(rows)
    temp.replace(path)


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def rng(cfg, *key):
    return np.random.default_rng([cfg["evaluation"]["seed"], *key])


def condition_samples(cfg, n):
    """Resample whole targets, using exactly the same indices in paired arms."""
    return rng(cfg, 90).integers(n, size=(cfg["evaluation"]["bootstrap"], n))


def interval(x):
    if not np.isfinite(x).all():
        raise ValueError("Undefined bootstrap statistic")
    return np.quantile(x, [0.025, 0.975]).tolist()


def destination(root, loss, seed):
    return root / loss / f"seed_{seed}"


@torch.inference_mode()
def encode(model, x, device):
    if x.ndim != 2 or not len(x):
        raise ValueError("Expected a non-empty group")
    return model.encoder(torch.as_tensor(x, device=device).unsqueeze(0))


@torch.inference_mode()
def decode(model, p, cfg, seed, r, condition, count):
    """One independent stream per seed, round and group. No loss-dependent key."""
    if p.shape[0] != 1 or count < 1:
        raise ValueError("Expected one population and a positive output size")
    noise = rng(cfg, 1, 1, seed, r, condition).standard_normal(
        (1, count, model.decoder.gene_dim), dtype=np.float32
    )
    out = model.decoder(p, torch.as_tensor(noise, device=p.device))
    if out.shape != noise.shape:
        raise ValueError("Invalid output shape")
    return out[0].cpu().numpy()


def moments(x):
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Invalid expression values")
    # Float32 means reproduce EXP_029's pseudobulk reduction.
    return np.stack((x.mean(0), x.var(0, ddof=1), (x == 0).mean(0, dtype=np.float32)))


def _bounds(ref, query):
    return (
        torch.searchsorted(ref, query, side="left", out_int32=True),
        torch.searchsorted(ref, query, side="right", out_int32=True),
    )


def rank_effect(x, sorted_ref):
    """P(X>C) + 0.5 P(X=C), with no assumption of pairwise cell correspondence."""
    lo, hi = _bounds(sorted_ref, x)
    return (
        (lo + hi)
        .sum(1, dtype=torch.float64)
        .div_(2.0 * x.shape[1] * sorted_ref.shape[1])
    )


@dataclass
class Sample:
    stats: np.ndarray
    ordered: torch.Tensor
    multiplicity: torch.Tensor
    ties: torch.Tensor

    @classmethod
    def from_cells(cls, x, device):
        stats = moments(x)
        ordered = torch.as_tensor(x, device=device).T.contiguous().sort(dim=1).values
        lo, hi = _bounds(ordered, ordered)
        size = hi - lo
        # A tie of size t adds t*(t^2-1), once per distinct value.
        ties = (size.to(torch.int64).square() - 1).sum(1)
        return cls(stats, ordered, size, ties)


@dataclass
class DE:
    q: np.ndarray
    log_fc: np.ndarray
    delta: np.ndarray
    u: np.ndarray
    top: np.ndarray

    @property
    def count(self):
        return len(self.top)


def ordered_sig(q, fc, alpha):
    hits = np.flatnonzero(q < alpha)
    # CellEval 0.8.2 uses ordinal ranks, preserving gene order within ties.
    return hits[np.argsort(-np.abs(fc[hits]), kind="stable")]


def de(x, c, alpha):
    """Two-sided, asymptotic Mann–Whitney U with continuity and pooled tie correction.

    Like pdex 0.3.0, apply BH separately within each perturbation. Reference
    and candidate are kept separate so either side may be reconstructed.
    """
    n, m = x.ordered.shape[1], c.ordered.shape[1]
    lo, hi = _bounds(c.ordered, x.ordered)
    u = (lo + hi).sum(1).cpu().numpy() / 2
    # A shared value with counts a and b adds 3ab(a+b) to the separate tie terms.
    # We visit each of the a copies once, hence the sum of 3b(a+b).
    b = (hi - lo).to(torch.int64)
    ties = (x.ties + c.ties + 3 * (b * (x.multiplicity + b)).sum(1)).cpu().numpy()
    var = n * m / 12.0 * (n + m + 1 - ties / ((n + m) * (n + m - 1.0)))
    z = np.divide(
        np.abs(u - n * m / 2) - 0.5,
        np.sqrt(np.maximum(var, 0)),
        out=np.zeros_like(u),
        where=var > 0,
    )
    q = false_discovery_control(np.minimum(1.0, 2 * ndtr(-z)), method="bh")
    a, c0 = x.stats[0], c.stats[0]
    # The PopPert scorer uses expm1 on log-space means and epsilon=0.
    # One-sided zeroes give infinite fold changes. Both zero gives logFC=0.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        fc = np.log2(np.expm1(a.astype(np.float64)) / np.expm1(c0.astype(np.float64)))
    fc[(a == 0) & (c0 == 0)] = 0.0
    if np.isnan(fc).any():
        raise ValueError("Invalid log fold changes")
    return DE(q, fc, a - c0, u / (n * m), ordered_sig(q, fc, alpha))


def comparison(de_real, de_pred, k):
    """Decompose missed top hits into nonsignificance and rank displacement."""
    true = de_real.top[:k]
    if not len(true):
        return 0.0, None
    detected = np.isin(true, de_pred.top).sum()
    hits = np.isin(true, de_pred.top[: len(true)]).sum()
    return float(hits / len(true)), float(detected / len(true))
