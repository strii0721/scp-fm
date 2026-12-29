"""Compositional population flow with an extended sparse operator."""

from src.nn.pop_fm.beta.compact.mixed import Mixed
from src.nn.scp_fm.augmented import AugmentedFlow


class MixedFlow(AugmentedFlow):
    position_type = Mixed
