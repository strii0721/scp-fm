"""One-step alpha decoders with either a frozen or a jointly trained encoder."""

from .variant_009 import FrozenPopulationMLP, MLPDecoder
from .variant_019 import NormanPopulationMLP

__all__ = ["FrozenPopulationMLP", "MLPDecoder", "NormanPopulationMLP"]
