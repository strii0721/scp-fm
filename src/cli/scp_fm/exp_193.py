"""Refit the conditional field in invertible metrics with identical additive observations."""

import json
import sys

import numpy as np

from src.cli.scp_fm.exp_184 import check, panels, partition, profile, profiles, root
from src.cli.scp_fm.exp_184 import out as original
from src.nn.pop_fm.beta.compact.metric import bank
from src.nn.scp_fm.augmented import AugmentedFlow

out = root.parent / "exp_193"


def options(final):
    old = json.loads((root.parent / "exp_189" / "decision.json").read_text())["chosen"]
    rules = {"in": old, "unit": "physical_1.0"}
    if final:
        clean = json.loads((root.parent / "exp_191" / "decision.json").read_text())[
            "chosen"
        ]
        if clean not in ["fixed", *rules.values()]:
            rules["out"] = clean
    return {
        name + suffix: (key, power)
        for name, key in rules.items()
        for suffix, power in [("", 1.0), ("_half", 0.5)]
    }


def load(name, panel):
    path = original / panel if name == "base" else out / panel
    return AugmentedFlow.load(path / name)


def fit(panel, rules):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    model = profile("comp5158", profiles / panel)
    t = dict(np.load(root / panel / "training.npz"))
    p = dict(np.load(profiles / panel / "table_composition.npz"))
    bg, _, idx, _, genes = partition(panel, "train", False)
    x = bg[np.random.default_rng([13700, 3, 1]).integers(len(bg), size=128)]
    basis = model.field.codec.model.codec
    ref = load("base", panel)
    scales = bank(basis, basis.take(t["controls"]), ref.field.scale)
    audit = {}
    if (d / "audit.json").exists():
        audit = json.loads((d / "audit.json").read_text())
    for name, (key, power) in rules.items():
        if (
            name in audit
            and audit[name]["key"] == key
            and audit[name]["power"] == power
        ):
            continue
        r = scales[key] ** power
        m = AugmentedFlow.fit_from(model, t, p, ref.chart.op.curve, multiplier=r)
        np.testing.assert_array_equal(m.field.scale, ref.field.scale * r)
        np.testing.assert_array_equal(m.field.center, ref.field.center)
        np.testing.assert_allclose(m.field.mean / r, ref.field.mean, atol=1.0e-9)
        a = m.encode(x)
        np.testing.assert_array_equal(a, ref.encode(x))
        z = m.coordinates(a)
        base = ref.coordinates(a)
        np.testing.assert_allclose(z / r, base, atol=2.0e-6)
        err = float(abs(m.from_coordinates(z) - a).max())
        assert err < 5e-4
        # Conjugating an old operator is exact; quantify float32 rounding separately.
        name0 = genes[idx[0]]
        ctx = tuple(v[0] for v in ref.prepare([name0]))
        dest = ref.path(base, ctx)
        backward = (r * dest) / r
        np.testing.assert_allclose(backward, dest, atol=1.0e-12)
        drift = tuple(v[0] for v in m.prepare([name0]))
        np.testing.assert_allclose(drift[1] / r, ctx[1], atol=2.0e-8)
        y = m.path(z, drift)[-1] / r
        info = check(m, d / name, x, name0)
        info.update(
            key=key,
            power=power,
            round_trip=err,
            max_multiplier=float(max(r)),
            min_multiplier=float(min(r)),
            conjugate=float(abs(backward - dest).max()),
            float_conjugate=float(abs((r * dest).astype("f") / r - dest).max()),
            mean=float(np.linalg.norm(m.field.mean / r - ref.field.mean)),
            drift=float(np.linalg.norm(drift[0] / r - ctx[0])),
            change=float(np.linalg.norm(y - dest[-1])),
            different=float(np.mean(m.decode(z) != ref.decode(base))),
        )
        print(panel, name, info)
        audit[name] = info
        (d / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    final = "early" not in sys.argv
    rules = options(final)
    print("selected", rules)
    for panel in ["H1", *panels]:
        fit(panel, rules)
    (out / ("final.json" if final else "initial.json")).write_text(
        json.dumps(rules, indent=2)
    )
