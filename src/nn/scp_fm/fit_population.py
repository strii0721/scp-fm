"""Fit a compact population model without relying on any experimental cache."""

from dataclasses import replace

from src.nn.pop_fm.beta.allocation.allocation import Allocated, allocation, loss_table
from src.nn.scp_fm.fit_local import Budget, fit_local
from src.nn.scp_fm.omega import OmegaFlow
from src.nn.scp_fm.psi import AllocatedFlow


def base_budget(n_genes):
    if n_genes < 192:
        raise ValueError("At least three 64-gene blocks are needed")
    limit = min(10240, n_genes // 64 * 64)
    split = min(4096, limit - 64)
    return Budget(exact=min(3072, split - 64), split=split, limit=limit)


def measurements(b, cost, width):
    if width <= 0 or width % 4 or width > len(cost) * 64:
        raise ValueError(
            "Residual width must be positive, attainable and a multiple of four"
        )
    allocation_rank = allocation(cost, width, 0.9)
    return replace(Allocated.build(b, "blend", allocation_rank, True), strategy="pair")


def fit_population(
    control,
    perturbed,
    targets,
    sizes,
    genes,
    *,
    residual_width=4320,
    shape=None,
    seed=13700,
    workers=1,
    draws=8,
    ncontrol=384,
    keep=None,
    progress=None,
    **kwargs,
):
    """Rows in perturbed are concatenated in the order of the integer targets.

    shape=None uses all psi features. For omega supply (number of cross edges
    per remaining component, number of retained local features).
    """
    budget = base_budget(len(genes))
    if (
        residual_width <= 0
        or residual_width % 4
        or residual_width > len(genes) // 64 * 64
    ):
        raise ValueError("Invalid residual width for this gene panel")
    bank = {} if keep is None else keep
    parent = fit_local(
        control,
        perturbed,
        targets,
        sizes,
        genes,
        budget=budget,
        keep=bank,
        seed=seed,
        workers=workers,
        draws=draws,
        ncontrol=ncontrol,
        progress=progress,
        **kwargs,
    )
    b = parent.field.codec.model.codec
    cost = loss_table(b, bank["controls"], "blend")
    c = measurements(b, cost, residual_width)
    if keep is not None:
        keep["cost"] = cost
    m = AllocatedFlow.with_codec(parent, bank, c)
    if shape is None:
        return m
    return OmegaFlow.fit_from(m, bank, *shape)
