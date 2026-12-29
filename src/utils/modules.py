"""Resolve component paths in current YAML files and archived experiment configs."""

from importlib import import_module
from types import ModuleType

# Keep the original strings in saved configurations for reproducible fingerprints.
_LEGACY_PATHS = {
    "src.data.interval_holdout": "src.data.pop_fm.interval_holdout",
    "src.evaluation.block_reconstruction": "src.evaluation.pop_fm.epsilon.block_reconstruction",
    "src.evaluation.block_retrieval": "src.evaluation.pop_fm.epsilon.block_retrieval",
    "src.evaluation.cross_precision": "src.evaluation.pop_fm.epsilon.cross_precision",
    "src.evaluation.deep_expression_tree": "src.evaluation.pop_fm.epsilon.deep_expression_tree",
    "src.evaluation.half_gene_budget": "src.evaluation.pop_fm.epsilon.half_gene_budget",
    "src.evaluation.reserved_reconstruction": "src.evaluation.pop_fm.reconstruction.reserved_reconstruction",
    "src.evaluation.reserved_retrieval": "src.evaluation.pop_fm.reconstruction.reserved_retrieval",
    "src.evaluation.second_population": "src.evaluation.pop_fm.epsilon.second_population",
    "src.nn.adjusted_population": "src.nn.pop_fm.beta.grouped.adjusted_population",
    "src.nn.fixed_population": "src.nn.pop_fm.beta.grouped.fixed_population",
    "src.nn.full_groups": "src.nn.pop_fm.beta.grouped.full_groups",
    "src.nn.gaussian_population": "src.nn.pop_fm.beta.grouped.gaussian_population",
    "src.nn.grouped_population": "src.nn.pop_fm.beta.grouped.grouped_population",
    "src.nn.population_sampler": "src.nn.pop_fm.beta.grouped.population_sampler",
    "src.nn.stratified_population": "src.nn.pop_fm.beta.grouped.stratified_population",
    "src.nn.whole_blocks": "src.nn.pop_fm.epsilon.whole_blocks",
}


def load_component(name: str) -> ModuleType:
    """Resolve a configured component without modifying the saved configuration."""
    return import_module(_LEGACY_PATHS.get(name, name))
