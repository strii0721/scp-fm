"""Estimate population flows incorporating separate additive spectral and marginal measurements."""

import json
import sys
import time

import numpy as np

from src.cli.pop_fm.exp_161 import load as profile
from src.cli.pop_fm.exp_161 import out as profiles
from src.cli.pop_fm.exp_161 import panels, root
from src.cli.pop_fm.exp_177 import Spectrum
from src.cli.pop_fm.exp_177 import out as operators
from src.cli.pop_fm.exp_178 import load as load_spectral
from src.cli.pop_fm.exp_178 import out as spectra
from src.cli.pop_fm.exp_181 import out as masks
from src.cli.pop_fm.exp_182 import out as shrinkage
from src.cli.pop_fm.exp_183 import out as curve_root
from src.cli.scp_fm.exp_170 import check
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.compact.curve import Curve
from src.nn.pop_fm.beta.compact.moments import Margins
from src.nn.pop_fm.beta.compact.reliability import Reliability
from src.nn.scp_fm.augmented import AugmentedFlow, margin_bank
from src.nn.scp_fm.spectral import prefix

out = root.parent / "exp_184"
modes = {1024: ("fixed", 0.75), 2560: ("fixed", 0.75), 5120: ("adaptive", 0.5)}
configs = {
    "base": (0, 0),
    "s128": (128, 0),
    "s512": (512, 0),
    **{f"m{j}": (0, j) for j in modes},
    **{f"both{j}": (512, j) for j in modes},
}


def load(name, d):
    return AugmentedFlow.load(d / name)


def fit(panel):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    model = profile("comp5158", profiles / panel)
    t = dict(np.load(root / panel / "training.npz"))
    p = dict(np.load(profiles / panel / "table_composition.npz"))
    ref = np.load(spectra / panel / "spectral.npz")
    bank = (Spectrum.load(operators / panel / "wide.npz"), ref["controls"], ref["full"])
    curve = Curve.load(curve_root / panel / "curve.npz")
    cutoff = Margins.load(masks / panel / "raw.npz")
    reliability = Reliability.load(shrinkage / panel / "raw.npz")
    old = load_spectral("wide5670", spectra / panel)
    bg, cells, idx, _, genes = partition(panel, "train", True)
    op = cutoff.prefix(max(modes))
    obs = margin_bank(op, bg, cells, t, workers=4)
    np.savez(d / "measurements.npz", controls=obs[0], full=obs[1])
    print(panel, "precise", float(abs(op.take(t["controls"]) - obs[0]).max()))
    x = bg[np.random.default_rng([13700, 3, 1]).integers(len(bg), size=128)]
    audit = {}
    for name, (ns, nm) in configs.items():
        tic = time.perf_counter()
        sp = prefix(bank, ns) if ns else None
        mg = (cutoff.prefix(nm), reliability.prefix(nm), *modes[nm]) if nm else None
        m = AugmentedFlow.fit_from(model, t, p, curve, sp, mg, obs)
        elapsed = time.perf_counter() - tic
        assert m.width == model.width + ns + nm
        a = m.encode(x)
        np.testing.assert_array_equal(a[: model.width], model.encode(x))
        v = m.coordinates(a)
        u = m.from_coordinates(v)
        err = float(abs(a - u).max())
        repeat = float(abs(a - m.encode(np.tile(x, (2, 1)))).max())
        np.testing.assert_allclose(a, u, atol=5.0e-4)
        assert repeat < 1.0e-4
        if nm:
            np.testing.assert_allclose(obs[0][1, :nm], a[-nm:], atol=2.0e-5)
        if name in ("base", "s512"):
            alt = model if name == "base" else old
            np.testing.assert_array_equal(a, alt.encode(x))
            np.testing.assert_array_equal(v, alt.coordinates(a))
            kwargs = {} if name == "base" else {"preserve": 7}
            np.testing.assert_array_equal(
                m.decode(v, curve=False), alt.decode(v, strength=0.1, **kwargs)
            )
        info = check(m, d / name, x, genes[idx[0]])
        ctx = tuple(c[0] for c in m.prepare([genes[idx[0]]]))
        goal = m.transport(v, ctx)
        y = m.decode(goal)
        ext = slice(model.width, m.width)
        info.update(
            fit_seconds=elapsed,
            repeat=repeat,
            round_trip=err,
            extension_norm=float(np.linalg.norm(v[ext])),
            motion=float(np.linalg.norm(v[ext] - goal[ext])),
            curve_changed=float(np.mean(y != m.decode(goal, curve=False))),
            margin_changed=float(np.mean(y != m.decode(goal, margins="off")))
            if nm
            else 0.0,
        )
        print(panel, name, info, flush=True)
        audit[name] = info
        (d / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    v = json.loads((shrinkage / "decision.json").read_text())
    for n, (style, s) in modes.items():
        assert v["config"][v["chosen"][str(n)]] == ["raw", style, s, n]
    assert (
        json.loads((curve_root / "decision.json").read_text())["chosen"]
        == "moving_large"
    )
    for panel in sys.argv[1:] or ["H1", *panels]:
        fit(panel)
