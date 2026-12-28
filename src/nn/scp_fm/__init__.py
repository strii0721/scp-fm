"""Compose population encoding, perturbation prediction and decoding."""

__all__ = ["SCPFMModel"]


def __getattr__(name):
    if name == "SCPFMModel":
        from .model import SCPFMModel

        return SCPFMModel
    raise AttributeError(name)
