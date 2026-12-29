"""Read-only comparisons across independent cell panels. Bootstrap whole conditions."""

import functools
import json
import operator

import numpy as np

from src.cli.pop_fm.exp_270 import NAMES, OUT, PANELS, verified
from src.cli.pop_fm.score_269 import METRICS, digest, summarize
from src.data.pop_fm.observed import CONFIG as C
from src.data.pop_fm.observed import save_json
from src.evaluation.pop_fm.checks_270 import permutation

MID = "learned_128_balanced"


def load(p):
    return json.loads(p.read_text())


def ci(w, x):
    return [float(x.mean()), *np.quantile(w @ x, [0.025, 0.975]).tolist()]


def quant(a):
    x = [v for v in a if v is not None]
    if not x:
        return {"missing": len(a)}
    assert np.isfinite(x).all()
    return {
        "median": float(np.median(x)),
        "q95": float(np.quantile(x, 0.95)),
        "max": float(np.max(x)),
        "missing": len(a) - len(x),
    }


def scores(path, record, w):
    n = len(record["conditions"])
    tau = np.asarray(record["tau"])
    results = {}
    mean = {}
    arr = {}
    for label in ("empirical", "gamma", *NAMES):
        counts = []
        success = []
        aux = []
        a = []
        for seed in C["seeds"]:
            item = label + "_" + str(seed)
            f = path / (item + ".npz")
            desc = record["results"][item]
            assert desc["sha256"] == digest(f)
            with np.load(f) as data:
                b = data["a"]
                assert b.shape == (n, 4, len(METRICS) + 1) and np.isfinite(b).all()
                r = summarize(b, tau)
                assert all(desc[k] == v for k, v in r.items())
                assert np.all(b[:, :, -1] <= b[:, :, 0] + 1e-6)
                counts.append(r["count"])
                success.append(r["joint"])
                a.append(b)
                if data["aux"].size:
                    np.testing.assert_allclose(data["aux"].mean(axis=0), desc["aux"])
                    aux.append(desc["aux"])
        a = np.stack(a, axis=1)
        arr[label] = a
        avg = a.mean(axis=(0, 1, 2))
        mean[label] = a.mean(axis=(1, 2))
        result = {
            "mean": avg.tolist(),
            "count": counts,
            "joint": success,
            "within": (avg[:-1] <= tau).tolist(),
            "by_seed": a.mean(axis=(0, 2)).tolist(),
            "pass_rounds": (a.mean(axis=0) <= np.r_[tau, 0]).sum((0, 1))[:-1].tolist(),
            "support_bound_above": int((a[:, :, :, -1].mean(axis=0) > tau[0]).sum()),
        }
        if aux:
            result["aux"] = np.mean(aux, axis=0).tolist()
            result["cell_mse_improvement"] = 1 - result["aux"][0] / result["aux"][1]
        results[label] = result
    assert np.all(arr["empirical"][:, :, :, -1] == 0)
    for label, r in results.items():
        for other in (MID, "empirical"):
            diff = mean[label] - mean[other]
            r["w2_vs_" + other] = ci(w, diff[:, 0])
            r["centered_sw2_vs_" + other] = ci(w, diff[:, 4])
        r["nearest"] = ci(w, mean[label][:, -1])
    return results


def read_diag(path, rec, key):
    info = load(path / (key + ".json"))
    for k in ("input_hash", "counts", "conditions", "panel"):
        assert info[k] == rec[k]
    assert len(info["results"]) == 20
    return info["results"]


def diagnostics(path, record, seed):
    geo, stress, triple, finite = [
        read_diag(path, record, k) for k in ("geometry", "stress", "triple", "finite")
    ]
    n = len(record["conditions"])
    out = {}
    for label in ("mean", "gamma", *NAMES):
        items = (
            [label]
            if label in ("mean", "gamma")
            else [label + "_" + str(s) for s in C["seeds"]]
        )
        a = [geo[k] for k in items]
        assert all(len(g["votes"]) == n and len(g["distance"]) == 512 for g in a)
        votes = np.mean([g["votes"] for g in a], axis=0)
        assert np.isclose(votes.sum(), n)
        result = permutation(votes, seed)
        result["rho"] = float(np.mean([g["rho"] for g in a]))
        result["rho_by_seed"] = [g["rho"] for g in a]
        result["hit_by_seed"] = [g["hit"] for g in a]
        result["mse"] = np.mean([g["mse"] for g in a], axis=0).tolist()
        result["size"] = a[0]["size"]
        result["bias"] = [stress[k]["bias"] for k in items]
        np.testing.assert_allclose(
            result["bias"], [finite[k]["iid"] for k in items], atol=1e-12, rtol=1e-10
        )
        result["finite_bias"] = [finite[k]["finite"] for k in items]
        result["duplication"] = [finite[k]["duplication"] for k in items]
        rows = functools.reduce(operator.iadd, [stress[k]["rows"] for k in items], [])
        assert len(rows) == n * len(items)
        result["stress"] = {k: quant([r[k] for r in rows]) for k in rows[0]}
        rows = functools.reduce(operator.iadd, [triple[k] for k in items], [])
        assert len(rows) == n * len(items) and min(min(r["truth"]) for r in rows) > 0
        result["ordinary"] = float(np.mean([r["ordinary"] for r in rows]))
        result["paired"] = float(np.mean([r["paired"] for r in rows]))
        result["relative"] = float(np.median([r["relative"] for r in rows]))
        if label != "mean":
            signed = np.asarray([r["signed"] for r in rows])
            assert signed.shape == (len(rows), 4)
            result["decoded"] = float(0.5 + 0.5 * np.sign(signed).mean())
            result["signed"] = float(np.mean(signed))
            result["true_signed"] = float(np.mean([r["truth"] for r in rows]))
        out[label] = result
    return out


def report(panel):
    val = verified(panel)
    i = list(PANELS).index(panel)
    path = OUT / panel
    rec = load(path / "summary.json")
    ctrl = load(path / "control.json")
    n = PANELS[panel]
    assert len(rec["conditions"]) == n and rec["role"] == "test"
    assert ctrl["validation"] == val and len(ctrl["trace"]) == 3 * n
    assert rec["metrics"] == [*METRICS, "nearest"] and rec["seeds"] == C["seeds"]
    fp = path / "reference.npz"
    assert rec["reference"] == digest(fp)
    with np.load(fp) as f:
        draws = f["ref"].mean(0)
        tau = np.sort(draws, axis=0)[949]
        np.testing.assert_array_equal(tau, rec["tau"])
        assert f["ref"].shape == (n, 1000, len(METRICS))
        assert len(np.unique(f["ids"])) == n * 128
    rng = np.random.default_rng([27005, i])
    w = rng.multinomial(n, np.ones(n) / n, size=10000) / n
    res = scores(path, rec, w)
    diag = diagnostics(path, rec, [27006, i])
    files = ["summary", "geometry", "stress", "triple", "control", "finite"]
    summary = {
        "panel": panel,
        "n": n,
        "genes": C["datasets"][panel]["genes"],
        "metrics": rec["metrics"],
        "seeds": rec["seeds"],
        "tau": tau.tolist(),
        "control_rank_range": [
            min(a[0] for a in ctrl["trace"]),
            max(a[0] for a in ctrl["trace"]),
        ],
        "empirical_joint_calibration": float(np.mean((draws <= tau).all(axis=1))),
        "reconstruction": res,
        "encoding": diag,
        "sources": {name: digest(path / (name + ".json")) for name in files},
    }
    save_json(path / "report.json", summary)
    for k, r in res.items():
        print(panel, k, r["count"], sum(r["joint"]), np.round(r["mean"], 5))
    for k, r in diag.items():
        print(panel, k, *[round(r[t], 4) for t in ["hit", "rho", "paired"]], r["bias"])
    return summary
