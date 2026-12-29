"""Use linear cross-moment observations throughout the fitted population flow."""

from dataclasses import replace

from src.nn.pop_fm.beta.compact.cross_projection import CrossProjection
from src.nn.scp_fm.augmented import AugmentedFlow


class ProjectedFlow(AugmentedFlow):
    cross_type = CrossProjection


def with_cross(profile, operator):
    """Swap only training measurements. All velocity parameters must subsequently be fitted."""
    u = profile.field.codec
    core = replace(u.model, cross=operator)
    return replace(profile, field=replace(profile.field, codec=replace(u, model=core)))
