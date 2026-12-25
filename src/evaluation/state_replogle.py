"""STATE few-shot reconstruction. Keep both conventions for N=0 in the audit."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from src.utils.io import atomic_json_save

_CONTROL = "non-targeting"
_METRICS = ("discrimination_score_l1", "overlap_at_N", "de_spearman_sig")
COMBINE_SPLITS = True


# Reuse the EXP_026 vectorized implementation, parity-tested against pdex.
def _u_and_ties(target, ref, ref_ties):
    """Mann–Whitney U and tie correction, with sorted controls shared by all targets."""
    u = np.zeros(len(ref))
    ties = ref_ties.copy()
    for gene in range(len(ref)):
        values = np.sort(target[gene])
        pos = 0
        while pos < len(values):
            v = values[pos]
            end = pos + 1
            while end < len(values) and values[end] == v:
                end += 1
            left = np.searchsorted(ref[gene], v)
            right = np.searchsorted(ref[gene], v, side="right")
            t, s = end - pos, right - left
            u[gene] += t * (left + right) / 2
            # The control contribution s^3 - s was counted once. Replace
            # it by (s + t)^3 - (s + t) for the combined tied observations.
            ties[gene] += t * (t * t - 1 + 3 * s * (s + t))
            pos = end
    return u, ties


@lru_cache(maxsize=1)
def _compiled_ranks():
    # Keep training and unrelated benchmarks independent of the evaluation stack.
    from numba import njit

    return njit(nogil=True, cache=True)(_u_and_ties)


def _reference(control):
    ref = np.ascontiguousarray(control.T)
    ordered = np.sort(ref, axis=1)
    # One run-length computation per gene, shared by real and candidate groups.
    ties = np.empty(len(ref), dtype=np.float64)
    for j, row in enumerate(ordered):
        counts = np.diff(np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, len(row)])
        ties[j] = np.sum(counts**3 - counts)
    return ordered, ties, np.expm1(ref.mean(axis=1))


def _one_de(group, reference):
    """Vectorized equivalent of pdex 0.1.26 Wilcoxon defaults for one target."""
    from scipy.special import ndtr
    from scipy.stats import mannwhitneyu

    ref, ref_ties, baseline = reference
    target = np.ascontiguousarray(group.T)
    n1, n2 = len(group), ref.shape[1]
    n = n1 + n2
    u, ties = _compiled_ranks()(target, ref, ref_ties)
    # scipy.stats.mannwhitneyu: two-sided, continuity and tie corrections.
    sd = np.sqrt(n1 * n2 / 12 * ((n + 1) - ties / (n * (n - 1))))
    with np.errstate(divide="ignore"):
        z = (np.maximum(u, n1 * n2 - u) - n1 * n2 / 2 - 0.5) / sd
    p = np.minimum(1.0, 2 * ndtr(-z))
    # SciPy's automatic exact test applies per gene only to small untied samples.
    if min(n1, n2) <= 8:
        for i in np.flatnonzero(ties == 0):
            p[i] = mannwhitneyu(target[i], ref[i], method="exact").pvalue

    # pdex is_log1p=True, exp_post_agg=True, clip_value=20. Only zero
    # denominators/numerators are special; finite ratios are not clipped.
    mu = np.expm1(target.mean(axis=1))
    fc = np.divide(mu, baseline, out=np.full_like(mu, 20.0), where=baseline != 0)
    # pdex inserts Python scalars for zeroes. pandas consequently upcasts
    # the fold-change column before cell-eval takes its log2.
    if np.any(mu == 0) or np.any(baseline == 0):
        fc = fc.astype(np.float64)
    fc[mu == 0] = 1 / 20
    fc[(mu == 0) & (baseline == 0)] = 1
    if not np.isfinite(p).all() or not np.isfinite(fc).all():
        raise ValueError("Non-finite differential expression result")
    return p, fc


def _de(groups, reference, genes, threads):
    import polars as pl
    from scipy.stats import false_discovery_control

    with ThreadPoolExecutor(max_workers=threads) as pool:
        results = pool.map(lambda x: _one_de(x, reference), groups.values())
        p, fc = zip(*results, strict=True)
    # Like pdex 0.1.26, correct across ALL target-gene tests in this arm.
    p = np.concatenate(p)
    return pl.DataFrame(
        {
            "target": np.repeat(list(groups), len(genes)),
            "feature": np.tile(genes, len(groups)),
            "fold_change": np.concatenate(fc),
            "p_value": p,
            "fdr": false_discovery_control(p, method="bh"),
        }
    )


def _adata(groups, control, genes):
    import anndata as ad

    blocks = [*groups.values(), control]
    labels = np.repeat([*groups, _CONTROL], [len(x) for x in blocks])
    adata = ad.AnnData(X=np.concatenate(blocks), obs={"gene": labels})
    # cell-eval excludes the target from the PDS distances if its gene is present.
    adata.var_names = np.asarray(genes, dtype=str)
    return adata


def measure(pred, real, control, genes, ref, real_de, threads, dest):
    import polars as pl
    from cell_eval import MetricsEvaluator, metrics_registry
    from scipy.stats import spearmanr

    dest.mkdir(parents=True, exist_ok=True)
    evaluator = MetricsEvaluator(
        adata_pred=_adata(pred, control, genes),
        adata_real=_adata(real, control, genes),
        de_pred=_de(pred, ref, genes, threads),
        de_real=real_de,
        control_pert=_CONTROL,
        pert_col="gene",
        num_threads=threads,
        outdir=str(dest),
        allow_discrete=True,
    )
    rows, _ = evaluator.compute(
        skip_metrics=[k for k in metrics_registry.list_metrics() if k not in _METRICS],
        write_csv=False,
        break_on_error=True,
    )
    rows = rows.sort("perturbation")
    if rows.height != len(real) or set(rows["perturbation"]) != set(real):
        raise ValueError("Wrong set of test targets")
    names = rows["perturbation"].to_list()

    def counts(de):
        values = dict(de.filter_to_significant().group_by("target").len().iter_rows())
        return np.array([values.get(k, 0) for k in names])

    real_counts = counts(evaluator.de_comparison.real)
    pred_counts = counts(evaluator.de_comparison.pred)
    ok = real_counts > 0
    if not ok.any():
        raise ValueError("No defined overlap values")
    a, b, c = _METRICS
    pds, overlap, rho = (rows[k].to_numpy() for k in _METRICS)
    expected = spearmanr(real_counts[ok], pred_counts[ok]).statistic
    if (
        not np.isfinite(rho).all()
        or not np.isfinite(pds).all()
        or not np.isfinite(overlap).all()
    ):
        raise ValueError("Unexpected undefined STATE score")
    np.testing.assert_allclose(rho, expected, atol=1e-7)
    table = pl.DataFrame(
        {
            "perturbation": names,
            "n_real": [len(real[k]) for k in names],
            "n_candidate": [len(pred[k]) for k in names],
            "n_real_de": real_counts,
            "n_candidate_de": pred_counts,
            a: pds,
            b: overlap,
            "valid_overlap": ok,
        }
    )
    table.write_csv(dest / "results.csv")
    atomic_json_save(
        {"conditions": len(names), "no_real_de": int((~ok).sum())},
        dest / "coverage.json",
    )
    registered = {
        a: float(np.mean(pds)),
        b: float(np.mean(overlap[ok])),
        c: float(rho[0]),
    }
    published = dict(registered, overlap_at_N=float(np.mean(overlap)))
    return registered, published


def evaluate(pop, groups, folder, r, arm):
    threads = pop.cfg["evaluation"]["threads"]
    line = pop.cfg["datasets"][pop.split]["line"]
    if set(groups) != set(pop.test) or not all(
        k.startswith(line + "::") for k in groups
    ):
        raise ValueError("Invalid conditions or background")
    if not hasattr(pop, "state_reference"):
        real = {k.split("::", 1)[1]: pop.x[v] for k, v in pop.test.items()}
        control = pop.x[pop.roles["controls"][line]]
        ref = _reference(control)
        pop.state_reference = (real, control, ref, _de(real, ref, pop.genes, threads))
    real, control, ref, real_de = pop.state_reference
    pred = {k.split("::", 1)[1]: v for k, v in groups.items()}
    scores, official = measure(
        pred, real, control, pop.genes, ref, real_de, threads, folder
    )
    result = {"scores": scores, "official": official}
    if arm != "sampled":
        # iid decoder draws, so the prefix is a uniform subset independent of values.
        equal = {k: v[: min(len(real[k]), pop.cells)] for k, v in pred.items()}
        matched, matched_official = measure(
            equal, real, control, pop.genes, ref, real_de, threads, folder / "matched"
        )
        result.update(matched=matched, matched_official=matched_official)
    return result
