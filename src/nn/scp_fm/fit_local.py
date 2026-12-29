"""Fit the complete count encoder, readout and conditional flow from one training split.

Arguments are integer matrices. Perturbed rows are grouped by intervention, in
the order of targets. Neither test cells nor a pre-fitted model are needed.
Set BLAS threads to one before starting a multi-worker fit.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.local.mixed import DepthLocal
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.cross_moments import Basis
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.imputation import Readout
from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.pop_fm.beta.projection import BlockCodec
from src.nn.pop_fm.beta.copula.hurdle import Hurdle
from src.nn.pop_fm.beta.completion import covariance
from src.nn.pop_fm.beta.histograms import Histograms
from src.nn.pop_fm.beta.sparse.adaptive import Adaptive, response_axes
from src.nn.pop_fm.beta.sparse.covariance import Cross
from src.nn.sc_fm.nu_covariance import robust_weights
from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.response import fit_direct
from src.nn.scp_fm.upsilon import ShortFlow, Upsilon


@dataclass(frozen=True)
class Budget:
    exact: int = 3072
    split: int = 4096
    limit: int = 10240
    upper: int = 16
    lower: int = 16
    shared: int = 96
    cross: int = 12
    rank: int = 64


def validate(control, perturbed, idx, sizes, genes):
    g = len(genes)
    if (
        genes.ndim != 1
        or genes.dtype.kind != "U"
        or len(set(genes)) != g
        or "" in genes
        or g < 128
    ):
        raise ValueError("Expected >=128 unique gene names")
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or len(idx) < 6
        or idx.max() >= g
        or idx.min() < 0
        or len(set(idx)) != len(idx)
    ):
        raise ValueError("Expected >=6 distinct target indices in the measured panel")
    if (
        len(control) < 256
        or sizes.shape != idx.shape
        or sizes.dtype.kind not in "iu"
        or sizes.min() < 2
        or sizes.sum() != len(perturbed)
    ):
        raise ValueError("Expected >=256 controls and aligned intervention sizes")
    for x in [control, perturbed]:
        if len(x.shape) != 2 or x.shape[1] != g or x.dtype.kind not in "iu":
            raise ValueError("Expected cells by genes in integer counts")
        for j in range(0, len(x), 512):
            a = x[j : j + 512]
            if a.min() < 0 or a.sum(1, dtype=float).min() <= 0:
                raise ValueError("Negative count or empty library")


def pca(counts, k, seed):
    """Randomized PCA, 24 oversampling dimensions and five power iterations."""
    x = expression(pad(counts))
    mean = x.mean(0, dtype=float).astype("f")
    x -= mean
    omega = np.random.default_rng(seed).standard_normal((x.shape[1], k + 24), dtype="f")
    q = np.linalg.qr(x @ omega)[0]
    for _ in range(5):
        q = np.linalg.qr(x @ np.linalg.qr(x.T @ q)[0])[0]
    r = x.T @ q
    u, s, v = np.linalg.svd(r, full_matrices=False)
    return mean, np.ascontiguousarray(u[:, :k])


def pool_rows(control, perturbed, ids):
    split = len(perturbed)
    q = ids < split
    x = np.empty(
        (len(ids), control.shape[1]),
        dtype=np.result_type(control.dtype, perturbed.dtype),
    )
    x[q] = perturbed[ids[q]]
    x[~q] = control[ids[~q] - split]
    return x


def axes(control, perturbed, seed, evaluator_rows=None):
    rng = np.random.default_rng([seed, 1])
    n = len(control) + len(perturbed)
    k = min(n // 2, 8192)
    if evaluator_rows is None:
        a, b = rng.choice(n, (2, k), replace=False)
    else:
        b = np.asarray(evaluator_rows)
        if (
            b.dtype.kind not in "iu"
            or b.shape != (k,)
            or np.any(b < 0)
            or np.any(b >= n)
            or len(np.unique(b)) != k
        ):
            raise ValueError(
                "Expected distinct in-range evaluator rows of the original size"
            )
        a = rng.choice(np.setdiff1d(np.arange(n), b), k, replace=False)
    x = pool_rows(control, perturbed, a)
    mean, q = pca(x, 48, seed + 1)
    return Basis(mean, q, np.log(x.sum(1, dtype=float)).mean()), a, b


def aggregate(x, basis, stats):
    """One pass for all raw additive marginal and joint features."""
    f = expression(pad(x))
    pc = (f - basis.center) @ basis.axes
    ld = np.log(x.sum(1, dtype=float))
    t = np.column_stack([pc, ld - basis.log_depth])
    cov = t.T @ t / len(x)
    v = np.r_[
        f.mean(0, dtype=float),
        (f > 0).mean(0),
        (f * f).mean(0, dtype=float),
        ld.mean(),
        ld @ ld / len(x),
        cov[np.triu_indices(len(cov))][:-1],
    ].astype("f")
    h = stats.vector(
        (np.column_stack([ld, pc[:, :7]]) - stats.offset) / stats.scale, "mixed"
    )
    return v, h.astype("f")


def collect(control, perturbed, sizes, basis, stats, seed, workers, draws, ncontrol):
    if draws < 2 or ncontrol < 4 or workers < 1:
        raise ValueError("Invalid resampling design")
    edges = np.r_[0, np.cumsum(sizes, dtype=np.int64)]

    def group(i):
        rng = np.random.default_rng([seed, 2, i])
        x = perturbed[edges[i] : edges[i + 1]]
        # Avoid unusually large temporary arrays for high-coverage conditions.
        v, h = average(x, basis, stats)
        all_values = [(v, h)]
        for _ in range(draws):
            all_values.append(
                aggregate(x[rng.integers(len(x), size=128)], basis, stats)
            )
        return tuple(np.stack(z) for z in zip(*all_values, strict=True))

    def draw(i):
        rng = np.random.default_rng([seed, 3, i])
        return aggregate(control[rng.integers(len(control), size=128)], basis, stats)

    with ThreadPoolExecutor(workers) as ex:
        full, high = (
            np.stack(a) for a in zip(*ex.map(group, range(len(sizes))), strict=True)
        )
        bg, hc = (np.stack(a) for a in zip(*ex.map(draw, range(ncontrol)), strict=True))
    return dict(full=full, high=high, controls=bg, hc=hc)


def average(x, basis, stats):
    if len(x) <= 512:
        return aggregate(x, basis, stats)
    sums = [np.zeros(basis.size), np.zeros(256)]
    for i in range(0, len(x), 512):
        v = x[i : i + 512]
        for acc, z in zip(sums, aggregate(v, basis, stats), strict=True):
            acc += len(v) * z.astype(float)
    return tuple((a / len(x)).astype("f") for a in sums)


def state(ref, readout, hist, genes, idx, full, controls, high, hc, budget=Budget()):
    b = ref.basis
    base = ref.avg
    g = len(base)
    block = BlockCodec.fit(
        ref,
        base,
        controls,
        rank=16,
        low=4,
        split=budget.split,
        exact=0,
        orthogonal=True,
    )
    means = full[:, 0, :g]
    extra = response_axes(
        block, base, means, idx, count=min(budget.shared, len(idx) - 1)
    )
    codec = Adaptive.make(
        block,
        base,
        extra,
        budget.exact,
        budget.upper,
        budget.lower,
        limit=budget.limit,
        split=budget.split,
    )
    core = codec.take(full)
    j = codec.depth_index
    s = covariance(
        core.astype(float), core[..., codec.n_mean : j].astype(float), j, b.log_depth
    )
    cross = Cross.fit(budget.cross, "ordered", s[:, 0], s[:, 1:], b.log_depth)
    direct = means[np.arange(len(idx)), idx]
    beta = fit_direct(base[idx], direct)["slope"]
    muted = means.astype(float)
    muted[np.arange(len(idx)), idx] = base[idx]
    weights = robust_weights((muted - b.center) @ b.axes)
    train = dict(idx=idx, profiles=means - base, control=None)
    model = ShortFlow(codec, None, genes, base, train, cross, np.asarray(beta))
    shared = Upsilon(model, readout, hist, None)
    raw = np.concatenate([cross.take(core), high], axis=-1)
    c = np.column_stack([cross.take(codec.take(controls)), hc])
    return shared, (c, raw[:, 1:], raw[:, 0], direct, weights)


def fit_local(
    control,
    perturbed,
    targets,
    sizes,
    genes,
    *,
    seed=13700,
    workers=1,
    draws=8,
    ncontrol=384,
    budget=Budget(),
    keep=None,
    progress=None,
    evaluator_rows=None,
):
    """Return a fitted LocalFlow. The optional keep dict receives training summaries only."""
    genes = np.asarray(genes)
    idx = np.asarray(targets)
    sizes = np.asarray(sizes)
    validate(control, perturbed, idx, sizes, genes)
    if budget.limit > len(genes) or budget.rank < 2:
        raise ValueError("Invalid budget for this gene panel")
    log = progress or (lambda *_: None)
    b, a, e = axes(control, perturbed, seed, evaluator_rows)
    log("basis")
    rows = np.random.default_rng([seed, 4]).choice(
        len(control), min(8192, len(control)), replace=False
    )
    x = control[rows]
    readout = Hurdle.fit(x, b)
    hist = Histograms.fit(x, b, readout)
    stats = DepthLocal.fit(DepthLocal.points(x, b), readout.factors, seed=seed + 5)
    base = average(control, b, stats)[0][: len(genes)].copy()
    del x
    log("control")
    info = collect(control, perturbed, sizes, b, stats, seed, workers, draws, ncontrol)
    log("populations")
    full = info["full"]
    rm = Readout.fit(full.reshape(-1, full.shape[-1]), len(genes), 1)
    ref = PopulationCodec(
        b, rm, np.empty(0, int), np.zeros(50), np.ones(50), base, np.empty((0, 0))
    )
    shared, data = state(ref, readout, hist, genes, idx, **info, budget=budget)
    if keep is not None:
        keep.update(
            info,
            encoder_rows=a,
            evaluator_rows=e,
            factor_rows=rows,
            seed=seed,
            weights=data[-1],
            sizes=sizes,
        )
    log("estimated")
    return LocalFlow.fit(
        shared, stats, data, (0.65, 1.0), rank=min(budget.rank, len(idx) - 1)
    )
