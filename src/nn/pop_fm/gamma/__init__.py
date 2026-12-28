"""Pop-FM gamma with a shared MLP decoder and either a fixed or a trainable encoder."""

from .variant_009 import FrozenPopulationMLP, MLPDecoder
from .variant_019 import NormanPopulationMLP

__all__ = ["FrozenPopulationMLP", "MLPDecoder", "NormanPopulationMLP"]
