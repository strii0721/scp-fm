"""Recover expression profiles by decomposing population moment matrices."""

from importlib import import_module

# The continuous and multi-tag implementations only need NumPy.
_exports = {
    "BlockCode": "restore_blocks",
    "ContinuousMoments": "continuous",
    "GeometricMoments": "geometry",
    "MultiTagMoments": "multitag",
    "PopFMBlocks": "restore_blocks",
    "ProjectionCode": "projection",
    "ProjectionModel": "projection",
}
__all__ = list(_exports)


def __getattr__(name):
    if name not in _exports:
        raise AttributeError(name)
    obj = getattr(import_module(f"{__name__}.{_exports[name]}"), name)
    globals()[name] = obj
    return obj
