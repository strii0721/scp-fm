"""Paired target bootstrap, calibration status and three-way decisions."""

import argparse
import json
from pathlib import Path
import numpy as np

from .data import SHARED, BASE, ROUNDS, REPS, SEEDS, write_json

KINDS = ("mu", "zero", "plus", "cov")
SPEC = ("mu", "cov")
PASS = "pass"
FAIL = "fail"
UNC = "insufficient"


def read_blocks(folders, expected):
    blocks = []
    for seed, folder in folders.items():
        names = []
        for path in sorted(Path(folder).glob("[0-9][0-9].npz")):
            with np.load(path, allow_pickle=False) as data:
                b = str(data["b"])
                t = data["targets"].tolist()
                assert data["seed"] == seed and expected[b] == t
                one, pair = data["one"], data["pair"]
                assert one.shape[:3] == (ROUNDS, 2, len(t)) and pair.shape[:4] == (
                    ROUNDS,
                    2,
                    len(t),
                    len(t),
                )
                assert np.isfinite(one).all() and np.isfinite(pair).all()
                names.append(b)
                blocks.append(
                    (
                        seed,
                        b,
                        t,
                        dict(
                            zip(
                                data["one_names"].tolist(),
                                one.mean(0).transpose(2, 0, 1),
                            )
                        ),
                        dict(
                            zip(
                                data["pair_names"].tolist(),
                                pair.mean(0).transpose(3, 0, 1, 2),
                            )
                        ),
                        str(data["schedule"]),
                    )
                )
        assert sorted(names) == sorted(expected), (names, list(expected))
    for bg in expected:
        assert len({v[-1] for v in blocks if v[1] == bg}) == 1
    return blocks


def pool(blocks, rep=None, ci=False, draws=10000):
    targets = sorted({c for _, _, names, *_ in blocks for c in names})
    m = len(targets)
    name_ix = {c: i for i, c in enumerate(targets)}
    keys = list(blocks[0][3])
    pairs = list(blocks[0][4])
    u = np.zeros((m, len(keys) + 1))
    v = np.zeros((m, m, len(pairs) + 1))

    def select(a):
        return a.mean(0) if rep is None else a[rep]

    for seed, b, t, one, two, _ in blocks:
        ids = np.array([name_ix[c] for c in t])
        u[ids, :-1] += np.stack([select(one[k]) for k in keys], -1)
        u[ids, -1] += 1
        pair = np.stack([select(two[k]) for k in pairs], -1)
        loc = np.ix_(ids, ids)
        v[loc] += np.concatenate([pair, np.ones((*pair.shape[:2], 1))], -1) / (
            len(t) - 1
        )
    v[np.arange(m), np.arange(m)] = 0.0

    def evaluate(w):
        a = w @ u
        # Contract ordered pairs with the SAME resampling weights for each term.
        p = np.einsum("bi,ijk,bj->bk", w, v, w, optimize=True)
        if not (p[:, -1] > 0).all():
            raise ValueError("No eligible distinct target pair in a resample")
        out = {k: a[:, i] / a[:, -1] for i, k in enumerate(keys)}
        out.update({k: p[:, i] / p[:, -1] for i, k in enumerate(pairs)})
        for k in SPEC:
            out["lower_" + k] = out["S_" + k] - 0.8 * out["ref_" + k]
            out["upper_" + k] = out["S_" + k] - 1.2 * out["ref_" + k]
        return out

    result = {k: float(x[0]) for k, x in evaluate(np.ones((1, m))).items()}
    if not ci:
        return result
    gen = np.random.default_rng(12121)
    weights = gen.multinomial(m, np.full(m, 1.0 / m), size=draws).astype(float)
    estimates = evaluate(weights)
    intervals = {
        k: np.quantile(z, [0.025, 0.975], method="linear").tolist()
        for k, z in estimates.items()
    }
    if "J" in result and intervals["J"][0] > 0:
        result["Wratio"] = result["W128"] / result["J"]
    return {"point": result, "ci": intervals, "targets": m, "draws": draws}


def summary(folders, expected):
    blocks = read_blocks(folders, expected)
    data = pool(blocks, ci=True)
    data["platform"] = {r: pool(blocks, i) for i, r in enumerate(REPS)}
    data["seed"] = {str(s): pool([a for a in blocks if a[0] == s]) for s in folders}
    data["background"] = {
        b: pool([a for a in blocks if a[1] == b]) for b in sorted(expected)
    }
    return data


def negative(interval):
    l, u = interval
    return PASS if u < 0 else FAIL if l >= 0 else UNC


def positive(interval):
    l, u = interval
    return PASS if l > 0 else FAIL if u <= 0 else UNC


def merge(states):
    return FAIL if FAIL in states else UNC if UNC in states else PASS


def classify(data, cal=None, privileged=False):
    p = data["point"]
    intervals = data["ci"]
    decisions = {}
    if "J" in p:
        decisions["dW"] = (
            PASS if p["W64"] == p["W128"] == 0 else negative(intervals["dW"])
        )
        decisions["J"] = positive(intervals["J"])
    for k in KINDS:
        key = "E_" + k
        if p["v_" + k] > 0:
            value = negative(intervals[key])
        elif p["dXY_" + k] != 0:
            value = UNC
        else:
            value = PASS if p["dGX_" + k] == 0 else FAIL
        decisions[key] = value
    for k in SPEC:
        key = "S_" + k
        if intervals["ref_" + k][0] <= 0:
            decisions[key] = UNC
        else:
            decisions[key] = merge(
                [positive(intervals["lower_" + k]), negative(intervals["upper_" + k])]
            )
    if cal is not None:
        decisions = {k: v if cal.get(k, True) else UNC for k, v in decisions.items()}
    if privileged:
        decisions.update({k: "diagnostic" for k in decisions if k[0] in ("E", "S")})
    return decisions


def calibration():
    root = SHARED / "calibration"
    sanity = json.loads((root / "sanity.json").read_text())
    assert max(sanity["checks"].values()) < 1e-9
    expected = json.loads((SHARED / "design.json").read_text())["eligible"]["cal"]
    checks = {}
    for case in ("identity", "resample", "fixed", "shuffle"):
        report = summary({12121: root / case}, expected)
        checks[case] = report
        write_json(root / (case + ".json"), report)
    z = classify(checks["resample"])
    fixed = checks["fixed"]["ci"]
    shuffled = checks["shuffle"]
    negctrl = {
        k: fixed["ref_" + k][0] > 0 and fixed["lower_" + k][1] <= 0 for k in SPEC
    }
    by_cov = shuffled["point"]["v_cov"] > 0 and shuffled["ci"]["E_cov"][0] >= 0
    by_specific = (
        shuffled["ci"]["ref_cov"][0] > 0 and shuffled["ci"]["lower_cov"][1] <= 0
    )
    ok = {key: v == PASS for key, v in z.items()}
    for k in SPEC:
        ok["S_" + k] &= negctrl[k]
    if not (by_cov or by_specific):
        ok["E_cov"] = ok["S_cov"] = False
    result = dict(
        resample=z,
        fixed_rejected=negctrl,
        shuffle_m2=by_cov,
        shuffle_m3=by_specific,
        valid=ok,
        checks=sanity["checks"],
        moments=sanity["moments"],
    )
    print(result, flush=True)
    write_json(root / "status.json", result)


def formal(exp):
    root = BASE / "outputs" / f"exp_{exp}"
    cal = json.loads((SHARED / "calibration" / "status.json").read_text())
    expected = json.loads((SHARED / "design.json").read_text())["eligible"]["test"]
    scores = summary({s: root / f"seed{s}" / "test" for s in SEEDS}, expected)
    audit = {}
    controls = {}
    for seed in SEEDS:
        sub = root / f"seed{seed}"
        audit[seed] = {
            k: json.loads((sub / f"{k}.json").read_text()) for k in ["audit", "run"]
        }
        assert audit[seed]["run"]["finished"] and audit[seed]["run"]["seed"] == seed
        assert audit[seed]["run"]["trace"]["requests"] == 2 * ROUNDS * sum(
            map(len, expected.values())
        )
        assert all(audit[seed][k]["trace"]["failures"] == 0 for k in ["run", "audit"])
        controls[seed] = audit[seed]["run"]["control"]
    scores["control"] = {
        k: float(np.mean([v[k] for v in controls.values()])) for k in ["W64", "W128"]
    }
    scores["audit"] = audit
    scores["calibration"] = cal
    scores["unadjusted"] = classify(scores)
    decisions = classify(scores, cal["valid"], privileged=exp == 274)
    checks = all(audit[s]["audit"]["passed"] for s in SEEDS)
    scores["decisions"] = decisions
    scores["status"] = merge(
        list(decisions.values()) + [PASS if checks and exp != 274 else FAIL]
    )
    print(exp, scores["status"], decisions, flush=True)
    write_json(root / "results.json", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=["cal", "271", "272", "273", "274"])
    args = p.parse_args()
    if args.which == "cal":
        calibration()
    else:
        formal(int(args.which))
