"""Explicit population statistics with several ways to reconstruct cells."""

from importlib import import_module

# Keep the NumPy-only decoders usable without importing PyTorch.
_exports = {
    "GroupedModel": "grouped",
    "MomentEncoder": "pop_v2_encoder",
    "PopulationV2": "pop_v2",
    "RankDecoder": "rank_decoder",
    "load_population_v2": "pop_v2_restore",
}
__all__ = list(_exports)


def __getattr__(name):
    if name not in _exports:
        raise AttributeError(name)
    obj = getattr(import_module(f"{__name__}.{_exports[name]}"), name)
    globals()[name] = obj
    return obj
