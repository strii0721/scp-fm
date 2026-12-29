"""Generate draws in unmeasured directions without accepting a target or an input population."""

import numpy as np

from src.nn.pop_fm.beta.compact.conditional_draws import Completion
from src.nn.pop_fm.beta.compact.switches import adjust


def sample(m, op: Completion, y, seed, style="normal", amount=1.0, pilot=None):
    if m.chart.op.ns or m.chart.op.nm or op.codec is not m.field.codec.model.codec:
        raise ValueError(
            "Expect a matching population model without added spectra or margins"
        )
    full, h = m.lift(y)
    mu = full[: len(m.genes)]
    if style == "multiplier" and pilot is None:
        pilot = m.decode(y, seed)
    if style == "atom_4":
        from src.nn.pop_fm.beta.compact.positive_draws import draw

        if amount != 1:
            raise ValueError("The sparse mean prior uses unit dispersion")
        v = draw(op, mu, [seed], "atom", 4)[0]
    else:
        v = op.draw(mu, style, [seed], amount, pilot)[0]
    a = op.prior.replace(op.codec, full, v - mu, 1.0)
    target = m.chart.op.curve.apply(a, "moving", "large")
    np.testing.assert_allclose(target[: len(mu)], v, atol=2.0e-6)
    r = m.codec.reader(h, seed, 128)
    b = r.shape(r.marginal(target), target, 4)
    c = adjust(b, m.codec.basis.axes, m.chart.profile, m.profile_at(y), seed, 0.1, 1)[0]
    return target, c
