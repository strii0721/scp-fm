"""Count-to-count conditional population transport, with a fixed-width message.

This entry point needs only training counts, gene names and intervention groups.
No experiment folders, evaluation axes, test profiles or pre-trained weights.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.compact.curve import Curve
from src.nn.pop_fm.beta.compact.metric import bank
from src.nn.pop_fm.beta.allocation.allocation import loss_table
from src.nn.scp_fm.augmented import AugmentedFlow
from src.nn.scp_fm.composition import ProfileFlow, ProfileProjection, profile_bank
from src.nn.scp_fm.fit_local import fit_local
from src.nn.scp_fm.fit_population import base_budget, measurements
from src.nn.scp_fm.omega import Graph, LocalProjection, training_moments

METRIC = "abundance_0.05_0.01_0.4"
FORMAT = "pop-fm-omega-v1"
DEFAULT = 2816


def build_family(parent, train, profiles, budgets, *, progress=None):
    """Reuse only fitted training statistics, recomputing every flow field."""
    log = progress or (lambda *_: None)
    u = parent.field.codec
    old = u.model
    source = old.codec
    genes = len(source.avg)
    k = min(16, source.extra.shape[1])
    b = replace(source, extra=source.extra[:, :k].copy())
    cost = loss_table(b, train["controls"], "blend")
    graph_stats, local = training_moments(parent, train)
    graph = Graph.learn(graph_stats, b.basis.log_depth, 8)
    projection = LocalProjection.fit(local, 128)
    hist = ProfileProjection(projection.axes, profiles[0])
    p = {"controls": profiles[1], "full": profiles[2]}
    curve = Curve.fit(train["controls"], genes)
    log("measurements")
    for budget in budgets:
        c = measurements(b, cost, budget)
        codec = replace(u, model=replace(old, codec=c, cross=graph), hist=hist)
        # Only schema, nuisance parameters and rank are taken from the parent.
        # Both fits below rebuild locations, residuals and the conditional field.
        schema = ProfileFlow(
            replace(parent.field, codec=codec),
            parent.stats,
            parent.local_strength,
            parent.depth_strength,
            True,
        )
        raw = AugmentedFlow.fit_from(schema, train, p, curve)
        multiplier = bank(c, c.take(train["controls"]), raw.field.scale)[METRIC]
        model = AugmentedFlow.fit_from(schema, train, p, curve, multiplier=multiplier)
        if model.width != budget + k + 742:
            raise ArithmeticError("Unexpected width for compact population flow")
        log("fitted", budget, model.width)
        yield budget, model


def fit_family(
    control,
    perturbed,
    targets,
    sizes,
    genes,
    *,
    budgets=(DEFAULT,),
    seed=13700,
    workers=1,
    draws=8,
    ncontrol=384,
    progress=None,
    evaluator_rows=None,
    keep=None,
    outside=False,
):
    """Fit one or more models to a single training background.

    Each row of control and perturbed holds integer counts for genes in order.
    Targets are distinct column numbers. The i-th consecutive block of sizes[i]
    perturbed cells is the training condition for targets[i]. Seeded disjoint
    PCA row sets let a separate evaluation procedure use its own projection.
    """
    names = np.asarray(genes)
    if names.ndim != 1 or not budgets or len(set(budgets)) != len(budgets):
        raise ValueError("Expected ordered genes and distinct measurement budgets")
    if any(
        not isinstance(k, (int, np.integer))
        or k <= 0
        or k % 4
        or k > len(names) // 64 * 64
        for k in budgets
    ):
        raise ValueError(
            "Budget must be a positive multiple of four within complete 64-gene blocks"
        )
    if outside and names[-1] != "__outside__":
        raise ValueError("Outside-mass column must be explicitly labelled")
    if min(draws, ncontrol, workers, seed + 1) <= 0:
        raise ValueError("Positive resampling settings and nonnegative seed required")
    data = {}
    m = fit_local(
        control,
        perturbed,
        targets,
        sizes,
        names,
        seed=seed,
        workers=workers,
        budget=base_budget(len(names)),
        draws=draws,
        ncontrol=ncontrol,
        progress=progress,
        keep=data,
        evaluator_rows=evaluator_rows,
    )
    if keep is not None:
        for key in ["encoder_rows", "evaluator_rows", "factor_rows"]:
            keep[key] = data[key].copy()
    p = profile_bank(
        m.codec.basis,
        control,
        perturbed,
        np.asarray(sizes),
        data,
        workers=workers,
        seed=seed,
        outside=outside,
    )
    return dict(build_family(m, data, p, budgets, progress=progress))


def fit(control, perturbed, targets, sizes, genes, *, budget=DEFAULT, **kwargs):
    """Fit and return a self-contained model. Default budget yields 3574 dimensions with >=17 training targets."""
    return fit_family(
        control, perturbed, targets, sizes, genes, budgets=(budget,), **kwargs
    )[budget]


def fingerprint(directory):
    """Identify a model from its serialized arrays, including the ordered vocabulary."""
    h = hashlib.sha256()
    for f in sorted(Path(directory).iterdir()):
        if f.suffix not in (".npy", ".npz"):
            continue
        h.update(f.name.encode() + b"\0")
        with f.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def save_bundle(model, path):
    """Refuse replacing an existing result. Manifest is written only on success."""
    if type(model) is not AugmentedFlow:
        raise TypeError(
            "Expected an omega population model with the standard measurements"
        )
    d = Path(path)
    d.mkdir(parents=True, exist_ok=False)
    model.save(d)
    manifest = dict(
        format=FORMAT,
        genes=len(model.genes),
        width=model.width,
        training_groups=len(model.field.codec.model.train["idx"]),
        id=fingerprint(d),
    )
    (d / "population.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_bundle(path):
    d = Path(path)
    manifest = json.loads((d / "population.json").read_text(encoding="utf-8"))
    if manifest["format"] != FORMAT or manifest["id"] != fingerprint(d):
        raise ValueError("Incompatible or incomplete population model")
    model = AugmentedFlow.load(d)
    if model.width != manifest["width"] or len(model.genes) != manifest["genes"]:
        raise ValueError("Wrong model dimensions")
    return model, manifest["id"]


def validate_input(model, counts, genes):
    if (
        counts.ndim != 2
        or len(counts) == 0
        or counts.dtype.kind not in "iu"
        or counts.shape[1] != len(model.genes)
        or not np.array_equal(model.genes, genes)
        or counts.min() < 0
        or counts.sum(1, dtype=float).min() <= 0
    ):
        raise ValueError("Expected nonempty integer libraries in the fitted gene order")


def encode(model, counts, genes):
    validate_input(model, counts, genes)
    return model.coordinates(model.encode(counts))


def checked(model, z):
    if z.shape != (model.width,) or z.dtype.kind != "f" or not np.isfinite(z).all():
        raise ValueError("Expected a finite flow vector for this population")
    return z


def transport(model, z, target):
    if target == "__outside__":
        raise ValueError("Outside mass is not an intervention")
    ctx = tuple(v[0] for v in model.prepare([target]))
    return checked(model, model.transport(checked(model, z), ctx))


def decode(model, z, seed=17):
    """Only a flow state and a fresh random seed reach the count reader."""
    return model.decode(checked(model, z), seed=seed, n=128)


def predict(model, counts, genes, target, seed=17):
    if len(counts) != 128:
        raise ValueError("Prediction uses one population of 128 control cells")
    z = encode(model, counts, genes)
    y = transport(model, z, target)
    return decode(model, y, seed), z, y
