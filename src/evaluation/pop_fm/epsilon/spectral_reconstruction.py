"""Nine archived metrics on the original inputs, including the original tau."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from src.evaluation.pop_fm.bootstrap.pop_bootstrap import METRICS
from src.evaluation.pop_fm.reconstruction.pop_diagnosis import read_rows, rng, save_rows
from src.evaluation.pop_fm.refine_scores import aggregate, score_batch
from src.nn.pop_fm.epsilon.fit_spectrum import spectrum
from src.nn.pop_fm.epsilon.spectral_population import SpectralPopulation
from src.utils.io import atomic_json_save

ARMS = ("corrected", "initial")


def _seeds(arms, fixed, seeds):
    # Use -1 only to label deterministic outputs. Do not count them as trials.
    return {k: ([-1] if k in fixed else seeds) for k in arms}


def evaluate_spectral(
    cfg,
    data,
    models,
    li,
    home,
    device,
    dimension,
    *,
    arms=ARMS,
    fixed=(),
    draw=None,
    build=None,
    observe=None,
):
    pc, meta = spectrum(cfg, data, device)
    old = models["iid"]
    width = cfg["dataset"]["cells"]
    marg = old.experts[0].marginal
    extras = []
    if build is None:
        d = dimension(len(data.genes), width, marg.centers.shape[1], old.info["size"])
        g = SpectralPopulation(marg, pc, width, d, device)
    else:
        g, extras = build(cfg, data, pc, li, home, device)
        d = g.v.shape[1]
    print("Projection size", d, "Float32 equivalents", g.size, flush=True)
    health = []
    details = {
        "projections": d,
        "code_f32": g.size,
        "delta_f32": old.info["size"],
        "fit": meta,
    }

    seeds = cfg["evaluation"]["seeds"]
    schedule = _seeds(arms, fixed, seeds)
    rows = []
    rounds = cfg["evaluation"]["reconstruction_rounds"]

    def collect(label, job):
        scored = job.result()
        for arm, scores in scored.items():
            for i, s in enumerate(schedule[arm]):
                for r in range(rounds):
                    rows.append(
                        dict(
                            arm=arm,
                            target=label,
                            seed=s,
                            round=r,
                            **dict(
                                zip(
                                    METRICS,
                                    map(float, scores[i * rounds + r]),
                                    strict=True,
                                )
                            ),
                        )
                    )

    with ThreadPoolExecutor(max_workers=cfg["audit"]["workers"]) as pool:
        pending = []
        for j, name in enumerate(data.labels):
            x = data.x[data.inputs.input_ids[j]]
            # Every archived input is encoded once with all its cells.
            y = {
                arm: np.empty((len(stream), *x.shape), dtype=x.dtype)
                for arm, stream in schedule.items()
            }
            for r, a in enumerate(x):
                code = g.encode(torch.as_tensor(a, device=device))
                z = g.recover(code)
                health.append(
                    {
                        "target": name,
                        "round": r,
                        "rank": len(z.scores),
                        "weight_error": float(
                            (z.probabilities - 1 / len(a)).abs().max()
                        ),
                        "smallest": z.smallest_eigenvalue,
                        "gap": z.key_separation,
                    }
                )
                if draw is None:
                    for i, s in enumerate(seeds):
                        for arm, out in g.generate(
                            z, len(a), rng(cfg, 48, s, li, j, r)
                        ).items():
                            y[arm][i, r] = out.cpu().numpy()
                else:
                    draws = draw(cfg, g, z, len(a), seeds, li, j, r)
                    if set(draws) != set(schedule):
                        raise ValueError("Missing output")
                    for arm, out in draws.items():
                        if tuple(out.shape) != y[arm][:, r].shape:
                            raise ValueError("Wrong sample size")
                        y[arm][:, r] = out.cpu().numpy()
                if observe is not None:
                    health[-1].update(observe(g, z, torch.as_tensor(a, device=device)))
            for arm, values in y.items():
                y[arm] = values.reshape(-1, *x.shape[1:])

            # Submit moderate-sized CPU chunks to the unchanged evaluator.
            def score(y, x, active):
                chunks = {arm: [] for arm in y}
                for length in sorted({len(a) for a in y.values()}):
                    for start in range(0, length, cfg["audit"]["batch"]):
                        sl = slice(start, min(length, start + cfg["audit"]["batch"]))
                        d = score_batch(
                            {k: a[sl] for k, a in y.items() if len(a) == length},
                            x[sl],
                            data.stats,
                            active[sl],
                        )
                        for k, v in d.items():
                            chunks[k].append(v)
                return {k: np.concatenate(v) for k, v in chunks.items()}

            pending.append(
                (
                    name,
                    pool.submit(
                        score,
                        y,
                        np.tile(x, (len(seeds), 1, 1)),
                        np.tile(data.eligible[j], (len(seeds), 1)),
                    ),
                )
            )
            if len(pending) >= cfg["audit"]["workers"]:
                collect(*pending.pop(0))
            print(j + 1, len(data.labels), name, flush=True)
        for job in pending:
            collect(*job)
    save_rows(home / "scores.csv", rows)
    save_rows(home / "diagnostics.csv", health)
    details["deficient"] = sum(q["rank"] < width for q in health)
    details["worst_weight_error"] = max(q["weight_error"] for q in health)
    atomic_json_save(details, home / "diagnostic.json")
    return [
        home / "scores.csv",
        home / "diagnostics.csv",
        home / "diagnostic.json",
        *extras,
    ]


def summarize(blocks, arms, seeds, rounds, counts, fixed=()):
    schedule = _seeds(arms, fixed, seeds)
    outputs = {k: [] for k in arms}
    for rows, n in zip(blocks, counts, strict=True):
        targets = sorted({d["target"] for d in rows})
        idx = {
            (r["arm"], r["target"], int(r["seed"]), int(r["round"])): r for r in rows
        }
        if (
            not len(targets) == n
            or len(rows) != len(idx)
            or len(idx) != sum(map(len, schedule.values())) * n * rounds
        ):
            raise ValueError("Unexpected record count")
        for k in arms:
            q = np.array(
                [
                    [float(idx[k, t, s, r][m]) for m in METRICS]
                    for t in targets
                    for s in schedule[k]
                    for r in range(rounds)
                ]
            )
            outputs[k].append(q.reshape(n, len(schedule[k]), rounds, len(METRICS)))
    return {k: aggregate(v) for k, v in outputs.items()}


def report(cfg, names, home, tau, *, arms=ARMS, fixed=()):
    summary = summarize(
        [read_rows(home / name / "scores.csv") for name in names],
        arms,
        cfg["evaluation"]["seeds"],
        cfg["evaluation"]["reconstruction_rounds"],
        cfg["dataset"]["conditions"],
        fixed,
    )
    summary["tau"] = tau
    rows = [
        dict(arm=k, **dict(zip(METRICS, v.tolist(), strict=True)))
        for k, v in summary.items()
    ]
    save_rows(home / "scores.csv", rows)
    atomic_json_save(rows, home / "results.json")
    print(rows)
