"""Quantify the dependence of spectral measurements on moments and refit conditional flows."""

import json
import sys
import time

import numpy as np

from src.cli.scp_fm.exp_184 import (
    Spectrum,
    check,
    load_spectral,
    operators,
    panels,
    partition,
    profile,
    profiles,
    root,
    spectra,
)
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact.phase import convert, modes, moments
from src.nn.pop_fm.beta.completion import covariance
from src.nn.scp_fm.phase import PhaseFlow

out = root.parent / "exp_188"


def conditional(op, q, cov, approx, s):
    mu, v = moments(op, q, cov)
    _, w = moments(op, q, approx)
    a = np.stack([convert(op, s, mu, v, k) for k in modes], axis=-2)
    b = np.stack([convert(op, s, mu, w, k) for k in modes], axis=-2)
    return a, b, v, w


def training(model, x, op, s):
    g = model.field.codec.model
    b = g.codec
    z = b.take(x).astype(float)
    q = z[..., b.n_mean : b.depth_index]
    true = covariance(z, q, b.depth_index, b.basis.log_depth)
    approx = g.cross.matrix(g.cross.take(z))
    return conditional(op, q, true[..., :48, :48], approx[..., :48, :48], s)


def score_rows(a, c):
    actual, approx, v, w = a
    shift = actual - c[0].mean(0)
    estimated = approx - c[1].mean(0)
    error = estimated - shift
    rms = lambda t: np.sqrt(np.mean(t**2, axis=-1))
    return dict(
        total=rms(shift),
        in_chart=rms(estimated),
        chart_error=rms(error),
        var_error=rms(v - w),
        var_level=rms(v),
    )


def fit(panel):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    parent = profile("comp5158", profiles / panel)
    tr = dict(np.load(root / panel / "training.npz"))
    p = dict(np.load(profiles / panel / "table_composition.npz"))
    ref = np.load(spectra / panel / "spectral.npz")
    bank = (Spectrum.load(operators / panel / "wide.npz"), ref["controls"], ref["full"])
    op, c, t = bank
    ctrl = training(parent, tr["controls"], op, c)
    target = training(parent, tr["full"][:, 0], op, t[:, 0])
    np.savez(
        d / "train.npz",
        **score_rows(target, ctrl),
        modes=modes,
        control_exact=ctrl[0].mean(0),
        control_chart=ctrl[1].mean(0),
    )
    old = load_spectral("wide5670", spectra / panel)
    bg, _, idx, _, genes = partition(panel, "train")
    x = bg[np.random.default_rng([13700, 3, 1]).integers(len(bg), size=128)]
    points = old.codec.basis.projected(pad(x)).astype(float)
    shift = np.random.default_rng(18851).normal(size=48) * op.scale
    y = points + shift
    q = np.stack([points.mean(0), y.mean(0)])
    true = np.repeat(np.cov(points.T, ddof=0)[None], 2, axis=0)
    shifted = conditional(
        op, q, true, true, np.stack([op.encode(points), op.encode(y)])
    )[0]
    audit = {}
    for j, k in enumerate(modes):
        start = time.perf_counter()
        m = PhaseFlow.fit_from(parent, tr, p, bank, k)
        elapsed = time.perf_counter() - start
        a = m.encode(x)
        z = m.coordinates(a)
        np.testing.assert_array_equal(a, old.encode(x))
        b = m.from_coordinates(z)
        err = float(np.max(abs(a - b)))
        np.testing.assert_allclose(a, b, atol=2.0e-4)
        np.testing.assert_allclose(m.spectral_at(z), a[-512:], atol=2.0e-4)
        if k == "fixed":
            np.testing.assert_array_equal(z, old.coordinates(a))
            np.testing.assert_array_equal(m.field.scale, old.field.scale)
        changed = float(np.linalg.norm(shifted[0, j] - shifted[1, j]))
        if k in ("phase", "both"):
            assert changed < 1.0e-7
        info = check(m, d / k, x, genes[idx[0]])
        info.update(roundtrip=err, seconds=elapsed, translation=changed)
        audit[k] = info
        print(panel, k, info, flush=True)
    (d / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        fit(panel)
