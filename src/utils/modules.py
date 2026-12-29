"""Resolve component paths in current YAML files and archived experiment configs."""

from importlib import import_module
from types import ModuleType

# Keep the original strings in saved configurations for reproducible fingerprints.
_LEGACY_PATHS = {
    "src.data.interval_holdout": "src.data.pop_fm.interval_holdout",
    "src.evaluation.block_reconstruction": "src.evaluation.pop_fm.gamma.block_reconstruction",
    "src.evaluation.block_retrieval": "src.evaluation.pop_fm.gamma.block_retrieval",
    "src.evaluation.cross_precision": "src.evaluation.pop_fm.gamma.cross_precision",
    "src.evaluation.deep_expression_tree": "src.evaluation.pop_fm.gamma.deep_expression_tree",
    "src.evaluation.half_gene_budget": "src.evaluation.pop_fm.gamma.half_gene_budget",
    "src.evaluation.reserved_reconstruction": "src.evaluation.pop_fm.reconstruction.reserved_reconstruction",
    "src.evaluation.reserved_retrieval": "src.evaluation.pop_fm.reconstruction.reserved_retrieval",
    "src.evaluation.second_population": "src.evaluation.pop_fm.gamma.second_population",
    "src.nn.adjusted_population": "src.nn.pop_fm.beta.grouped.adjusted_population",
    "src.nn.fixed_population": "src.nn.pop_fm.beta.grouped.fixed_population",
    "src.nn.full_groups": "src.nn.pop_fm.beta.grouped.full_groups",
    "src.nn.gaussian_population": "src.nn.pop_fm.beta.grouped.gaussian_population",
    "src.nn.grouped_population": "src.nn.pop_fm.beta.grouped.grouped_population",
    "src.nn.population_sampler": "src.nn.pop_fm.beta.grouped.population_sampler",
    "src.nn.stratified_population": "src.nn.pop_fm.beta.grouped.stratified_population",
    "src.nn.whole_blocks": "src.nn.pop_fm.gamma.whole_blocks",
}


# The old gamma and delta names were reassigned. Only their specific
# historical submodules can be redirected unambiguously.
_OLD_POP_MODULES = {
    "chi": "beta.local",
    "delta.adjusted_population": "beta.grouped.adjusted_population",
    "delta.fit_fixed_population": "beta.grouped.fit_fixed_population",
    "delta.fit_interval": "beta.grouped.fit_interval",
    "delta.fixed_population": "beta.grouped.fixed_population",
    "delta.full_groups": "beta.grouped.full_groups",
    "delta.gaussian_population": "beta.grouped.gaussian_population",
    "delta.grouped_population": "beta.grouped.grouped_population",
    "delta.interval_moments": "beta.grouped.interval_moments",
    "delta.popfm_delta": "beta.grouped.model",
    "delta.population_sampler": "beta.grouped.population_sampler",
    "delta.stratified_population": "beta.grouped.stratified_population",
    "epsilon": "gamma",
    "epsilon.popfm_epsilon": "gamma.projection",
    "eta": "gamma.multitag",
    "gamma.decoder_adjustment": "alpha.mlp.decoder_adjustment",
    "gamma.variant_009": "alpha.mlp.variant_009",
    "gamma.variant_019": "alpha.mlp.variant_019",
    "iota": "beta.template",
    "kappa": "delta",
    "lambda_pop": "beta.cross_moments",
    "mu": "beta.full_panel",
    "nu": "beta.imputation",
    "omega": "beta.compact",
    "omicron": "delta.residual",
    "phi": "beta.coordinates",
    "pi": "beta.projection",
    "psi": "beta.allocation",
    "rho": "beta.copula",
    "sigma": "beta.completion",
    "tau": "beta.histograms",
    "theta": "gamma.geometry",
    "upsilon": "beta.sparse",
    "xi": "beta.signature",
    "zeta": "gamma.continuous",
}


def load_component(name: str) -> ModuleType:
    """Resolve old config names once, without changing the stored string."""
    path = _LEGACY_PATHS.get(name, name)
    for prefix in ("src.cli.pop_fm.", "src.evaluation.pop_fm."):
        if path.startswith(prefix + "epsilon."):
            return import_module(prefix + "gamma." + path[len(prefix + "epsilon."):])

    prefix = "src.nn.pop_fm."
    if path.startswith(prefix):
        suffix = path[len(prefix):]
        if suffix in _OLD_POP_MODULES:
            suffix = _OLD_POP_MODULES[suffix]
        else:
            root, sep, child = suffix.partition(".")
            suffix = _OLD_POP_MODULES.get(root, root) + sep + child
        path = prefix + suffix
    return import_module(path)
