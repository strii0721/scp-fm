"""Is the response basis useful after excluding the retrieval candidates?"""

import json
import sys
from dataclasses import replace

import numpy as np

from src.cli.scp_fm.exp_184 import check, panels, partition, profile, profiles, root
from src.cli.scp_fm.exp_184 import out as original
from src.nn.pop_fm.beta.allocation.allocation import loss_table
from src.nn.scp_fm.augmented import AugmentedFlow
from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.fit_population import measurements

out = root.parent / "exp_195"
configs = {
    "base": ("all", 4320),
    "none": (0, 4320),
    "reassign": (0, None),
    "small": (0, 4096),
    "thin": (0, 3264),
    "top16": (16, 4320),
    "top48": (48, 4320),
    "random": ("random", 4320),
}


def load(name, d):
    return AugmentedFlow.load((original / d.name if name == "base" else d) / name)


def change(parent, codec):
    u = parent.field.codec
    new = replace(u, model=replace(u.model, codec=codec))
    return replace(parent, field=replace(parent.field, codec=new))


def axes(b, v, seed=19501):
    if v == "all":
        return b.extra
    if v == "random":
        q = np.random.default_rng(seed).normal(size=b.extra.shape)
        a = b.basis.axes.astype(float)
        q -= a @ (a.T @ q)
        return np.linalg.qr(q, mode="reduced")[0]
    return b.extra[:, :v].copy()


def fit(panel):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    ref = load("base", d)
    prof = profile("comp5158", profiles / panel)
    tr = dict(np.load(root / panel / "training.npz"))
    p = dict(np.load(profiles / panel / "table_composition.npz"))
    original_codec = LocalFlow.load(root / panel / "model").field.codec.model.codec
    b = original_codec
    bg, _, idx, _, genes = partition(panel, "train", False)
    x = bg[np.random.default_rng([13700, 3, 1]).integers(len(bg), size=128)]
    old = None
    audit = {}
    if (d / "audit.json").exists():
        audit = json.loads((d / "audit.json").read_text())
    for name, (v, limit) in configs.items():
        if name in audit:
            continue
        print(panel, name, "prepare")
        if old != v:
            b = replace(original_codec, extra=axes(original_codec, v))
            cost = loss_table(b, tr["controls"], "blend")
            np.save(d / f"cost_{v}.npy", cost)
            old = v
        k = b.extra.shape[1]
        max_rank = original_codec.extra.shape[1]
        width = (4320 + max_rank // 4 * 4) if limit is None else limit
        codec = measurements(b, cost, width)
        modified = change(prof, codec)
        m = AugmentedFlow.fit_from(modified, tr, p, ref.chart.op.curve)
        info = check(m, d / name, x, genes[idx[0]])
        assert m.width == ref.width + width - 4320 + k - max_rank
        a = m.encode(x)
        y = m.coordinates(a)
        err = float(abs(a - m.from_coordinates(y)).max())
        dup = float(abs(a - m.encode(np.tile(x, (2, 1)))).max())
        assert err < 5e-4 and dup < 1e-4
        if name == "base":
            np.testing.assert_array_equal(a, ref.encode(x))
            np.testing.assert_array_equal(y, ref.coordinates(a))
            np.testing.assert_array_equal(
                ref.predict(x, genes[idx[0]])[0], m.predict(x, genes[idx[0]])[0]
            )
        info.update(
            rank=k,
            positions=width,
            repeat=dup,
            round_trip=err,
            exact=codec.exact,
            unobserved=len(genes) - codec.limit,
        )
        print(panel, name, info)
        audit[name] = info
        (d / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        fit(panel)
