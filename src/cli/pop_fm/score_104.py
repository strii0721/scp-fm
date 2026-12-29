"""Use signatures for conditional decoding. Verify more than encoder moments."""

import json
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.score_096 import (
    measure,
    metrics,
    score,
    seeds,
    setup,
    state,
)
from src.cli.pop_fm.score_096 import out as prep
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.pop_fm.beta.signature import Augmented

out = prep.parent / "exp_104"
arms = ["random", "guided", "permuted"]
extra = ["detected_w2", "standardized_slices", "tail_2_5", "signature_gap"]


def stats(c):
    v = measure(c, state["stats"])
    p = v["proj"]
    v["unit"] = (p - p.mean(0)) / p.std(0).clip(1e-7)
    v["rare"] = (np.abs(v["unit"]) > 2.5).mean()
    v["detected"] = np.sort((c > 0).mean(1))
    v["sig"] = state["model"].signature.encode(expression(pad(c)))
    return v


def evaluate(a, b):
    return np.r_[
        score(a, b),
        np.sqrt(np.mean((a["detected"] - b["detected"]) ** 2)),
        np.sqrt(np.mean((a["unit"] - b["unit"]) ** 2)),
        abs(a["rare"] - b["rare"]),
        np.linalg.norm(a["sig"] - b["sig"]),
    ]


def pair(i, seed, r):
    ids = state["targets"][state["names"][i]]
    n = min(128, len(ids) // 2)
    rng = np.random.default_rng([9630, i, seed, r])
    ia, ib = rng.choice(ids, (2, n), replace=False)
    a, v = state["ref"][ia], state["ref"][ib]
    return a, v, rng


def job(arg):
    ci, seed, r = arg
    a, b, rng = pair(ci, seed, r)
    n = len(a)
    other = pair((ci + 17) % 50, seed, r)[0]
    m = state["model"]
    z = m.encode(a)
    assert len(z) == 15866
    q = m.signature.encode(expression(pad(other)))
    goal = z[m.codec.width :]
    controls = state["c"][rng.choice(state["ntc"]["train"], 2 * n, replace=False)]
    candidates = m.signature.cells(expression(pad(controls)))
    ref = [stats(a), stats(b)]
    rows = []
    for subset in [
        np.arange(n),
        m.signature.select(candidates, goal, n),
        m.signature.select(candidates, q, n),
    ]:
        pred = m.codec.decode(z[: m.codec.width], controls[subset], seed)
        v = stats(pred)
        rows.append([evaluate(v, x) for x in ref])
    return rows


if __name__ == "__main__":
    setup()
    names = sorted(state["targets"])
    state.update(
        model=Augmented(PopulationCodec.load(prep.parent / "exp_100/codec.npz")),
        names=names,
    )
    tasks = [(ci, seed, r) for seed in seeds for r in range(2) for ci in range(50)]
    results = []
    with get_context("fork").Pool(12) as p:
        for k, x in enumerate(p.imap(job, tasks), 1):
            results.append(x)
            if k % 50 == 0:
                print("scored", k)
    values = np.array(results).reshape(6, 50, 3, 2, -1)
    assert np.isfinite(values).all()
    np.savez(
        out / "decode.npz",
        values=values,
        names=names,
        arms=arms,
        metrics=metrics + extra,
    )
    d = values.mean((0, 1))
    (out / "decoder.json").write_text(
        json.dumps(
            dict(arms=arms, metrics=metrics + extra, scores=d.tolist()), indent=2
        )
    )
    print("independent", d[:, 1].round(6))
