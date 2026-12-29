import numpy as np

from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from src.nn.scp_fm.comparisons import (
    Features,
    GlobalFlow,
    frequencies,
    pair_inverse,
    phase_shift,
    waves,
)
from src.nn.scp_fm.fit_local import Budget, fit_local
from src.nn.scp_fm.psi import AllocatedFlow


def test_new_global_models(tmp_path):
    rng = np.random.default_rng(80011)
    g = 512
    counts = rng.poisson(
        np.exp(rng.normal(size=(768, 1)) * 0.4 + rng.normal(size=(1, g)))
    )
    genes = np.array([f"g{i}" for i in range(g)])
    idx = np.arange(8)
    a = {}
    parent = fit_local(
        counts[:256],
        counts[256:],
        idx,
        np.full(8, 64),
        genes,
        budget=Budget(64, 128, 448, 16, 16, 7, 12, 5),
        draws=3,
        ncontrol=16,
        keep=a,
    )
    b = Allocated.build(
        parent.field.codec.model.codec, "blend", [64, 48, 32, 24, 16, 12, 4, 0]
    )
    m = pair_inverse(AllocatedFlow.with_codec(parent, a, b))
    b = m.field.codec.model.codec
    w = frequencies(counts[:256], b.basis)
    x = counts[:128]
    mu = expression(pad(x))
    targets = m.coordinates(
        np.concatenate([m.chart.cross.take(b.take(a["full"])), a["high"]], axis=-1)
    )[..., m.chart.j :]
    h = dict(
        targets=rng.normal(size=(*targets.shape[:2], 852)) * 0.01,
        controls=rng.normal(size=(16, 852)) * 0.01,
    )
    for kind in ["full", "linear", "wave"]:
        enc = Features(kind, b, w if kind == "wave" else w[:, :0], m)
        z = enc.encode(x)
        assert z.shape == (enc.width,)
        if kind == "wave":
            q = phase_shift(z, enc.offset, w)
            np.testing.assert_allclose(
                z, phase_shift(q, enc.offset, w, True), atol=1e-6
            )
            wave = waves(mu, np.log(x.sum(1)), b.basis, w).mean(0)
            np.testing.assert_allclose(z[-852:], wave, atol=2e-6)
        f, _ = GlobalFlow.fit(enc, a, h, targets)
        f.save(tmp_path / kind)
        u = GlobalFlow.load(tmp_path / kind, m)
        v = f.coordinates(z)
        context = tuple(t[0] for t in u.prepare([genes[-1]]))
        y = f.transport(v, context)
        np.testing.assert_array_equal(
            u.transport(u.coordinates(u.input.encode(x)), context), y
        )
        np.testing.assert_array_equal(f.decode(y, 17), u.decode(y, 17))
