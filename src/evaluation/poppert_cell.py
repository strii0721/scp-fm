"""EXP_029. PopPert cell-eval 0.8.2 metrics on a shared measured control.

Protocol: whd1125/PopPert f112db1, inference.py (gene mode) and run.sh.
DE follows pdex 0.3.0 in reference mode. Only the rank calculation is
accelerated, by sorting each control gene once for all conditions.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import blake2b
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

METRICS = ("overlap_at_100", "overlap_at_200", "pr_auc", "pearson_delta", "mae", "mse")
_CONTROL = "non-targeting"
_GROUPBY = "target_gene"


@lru_cache(maxsize=1)
def _rank_kernel():
    from numba import njit
    from numba_mwu._core import TWO_SIDED, _mwu_stats_from_rank_sum

    @njit(nogil=True, cache=True)
    def pvalues(test, ref, ties):
        n, m = test.shape[1], ref.shape[1]
        p = np.empty(len(test), dtype=np.float64)
        for i in range(len(test)):
            # R = U + n(n+1)/2. Each observation contributes one point for
            # every smaller control value and half a point for an equal one.
            ranks = n * (n + 1.0) / 2
            correction = ties[i]
            values = np.sort(test[i])
            first = 0
            while first < n:
                v = values[first]
                end = first + 1
                while end < n and values[end] == v:
                    end += 1
                lo = np.searchsorted(ref[i], v)
                hi = np.searchsorted(ref[i], v, side="right")
                a, b = end - first, hi - lo
                ranks += a * (lo + hi) / 2
                # Replace the control tie b^3-b by (a+b)^3-(a+b).
                correction += a * (a * a - 1 + 3 * b * (a + b))
                first = end
            _, p[i] = _mwu_stats_from_rank_sum(ranks, n, m, correction, True, TWO_SIDED)
        return p

    return pvalues


def _reference(control):
    from pdex._math import pseudobulk

    ordered = np.sort(np.ascontiguousarray(control.T), axis=1)
    ties = np.empty(len(ordered), dtype=np.float64)
    for j, row in enumerate(ordered):
        n = np.diff(np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, len(row)])
        ties[j] = np.sum(n**3 - n)
    ctrl_mean = pseudobulk(control, geometric_mean=True, is_log1p=True)
    return ordered, ties, ctrl_mean


def _de(groups, reference, genes, threads):
    import polars as pl
    from pdex._math import _expm1_vec, log2_fold_change
    from scipy.stats import false_discovery_control

    names = sorted(groups)
    ref, ties, ctrl_mean = reference
    kernel = _rank_kernel()

    def score(name):
        matrix = np.ascontiguousarray(groups[name])
        return kernel(np.ascontiguousarray(matrix.T), ref, ties), matrix.mean(axis=0)

    with ThreadPoolExecutor(max_workers=threads) as pool:
        pv, means = zip(*pool.map(score, names), strict=True)
    # pdex 0.3.0 corrects over the genes of each perturbation separately.
    # cell-eval sets epsilon=0 and leaves the optional CPM filter off.
    fdr = false_discovery_control(np.stack(pv), axis=1, method="bh")
    bulk = _expm1_vec(np.concatenate(means))
    lfc = log2_fold_change(bulk, np.tile(ctrl_mean, len(names)), epsilon=0.0)
    return pl.DataFrame(
        {
            "target": np.repeat(names, len(genes)),
            "feature": np.tile(genes, len(names)),
            "p_value": np.concatenate(pv),
            "fdr": fdr.ravel(),
            "log2_fold_change": lfc,
        }
    )


def _adata(groups, control, genes):
    import anndata as ad

    blocks = [control, *groups.values()]
    labels = np.repeat([_CONTROL, *groups], [len(a) for a in blocks])
    data = ad.AnnData(X=np.concatenate(blocks), obs={_GROUPBY: labels})
    data.var_names = genes
    return data


def _identity(real, control, genes):
    """Reject stale cached DE if the real cells, controls or column order change."""
    h = blake2b(digest_size=16)
    h.update(repr(tuple(genes)).encode())
    for key, matrix in [(_CONTROL, control), *real.items()]:
        h.update(repr((key, matrix.shape, matrix.dtype.str)).encode())
        h.update(np.ascontiguousarray(matrix))
    return h.digest()


def cell_scores(pop, pred, real, control, threads=4):
    """Return six official scores per target. Undefined AUPRC or Pearson is None."""
    import numba
    from cell_eval import MetricsEvaluator, metrics_registry

    if version("cell-eval") != "0.8.2" or version("pdex") != "0.3.0":
        raise RuntimeError("Expected EXP_029 cell-eval and pdex versions")
    genes = np.asarray(pop.data.genes, dtype=str)
    if (
        threads < 1
        or not real
        or _CONTROL in real
        or set(pred) != set(real)
        or not len(genes)
        or len(set(genes)) != len(genes)
    ):
        raise ValueError("Invalid PopPert labels, genes or thread count")
    for a in (control, *real.values(), *pred.values()):
        if (
            a.ndim != 2
            or a.shape[1] != len(genes)
            or not len(a)
            or not np.isfinite(a).all()
            or np.any(a < 0)
        ):
            raise ValueError(
                "Expected finite nonnegative expression on the published genes"
            )
    threads = min(threads, numba.config.NUMBA_NUM_THREADS)
    prior = numba.get_num_threads()
    numba.set_num_threads(threads)
    try:
        ident = _identity(real, control, genes)
        cache = getattr(pop, "_poppert_de", None)
        if cache is None or cache[0] != ident:
            ref = _reference(control)
            cache = pop._poppert_de = (ident, ref, _de(real, ref, genes, threads))
        _, ref, de_real = cache
        de_pred = _de(pred, ref, genes, threads)
    finally:
        numba.set_num_threads(prior)

    with TemporaryDirectory() as tmp:
        evaluator = MetricsEvaluator(
            adata_pred=_adata(pred, control, genes),
            adata_real=_adata(real, control, genes),
            de_pred=de_pred,
            de_real=de_real,
            pert_col=_GROUPBY,
            control_pert=_CONTROL,
            num_threads=threads,
            outdir=str(Path(tmp) / "scores"),
            # Already on the registered log scale. Neither infer a second
            # normalization nor use raw-count DE for rounded outputs.
            allow_discrete=True,
        )
        rows, _ = evaluator.compute(
            skip_metrics=[
                k for k in metrics_registry.list_metrics() if k not in METRICS
            ],
            write_csv=False,
            break_on_error=True,
        )
    if rows.height != len(real) or set(rows["perturbation"]) != set(real):
        raise ValueError("Unexpected cell-eval conditions")
    scores = {}
    for row in rows.iter_rows(named=True):
        key = row["perturbation"]
        scores[key] = {}
        for metric in METRICS:
            x = row[metric]
            if (x is None or np.isnan(x)) and metric in {"pr_auc", "pearson_delta"}:
                scores[key][metric] = None
            elif x is None or not np.isfinite(x):
                raise ValueError(f"Invalid {metric} for {key}")
            else:
                scores[key][metric] = float(x)
    return scores
