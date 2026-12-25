"""Nine archived metrics on the original inputs, including the original tau."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from src.cli.fit_spectrum import spectrum
from src.evaluation.pop_bootstrap import METRICS
from src.evaluation.pop_diagnosis import read_rows, rng, save_rows
from src.evaluation.refine_scores import aggregate, score_batch
from src.nn.spectral_population import SpectralPopulation
from src.utils.io import atomic_json_save

ARMS = ("corrected", "initial")


def evaluate_spectral(cfg, data, models, li, home, device, dimension):
    pc, meta = spectrum(cfg, data, device)
    old = models["iid"]
    width = cfg["dataset"]["cells"]
    marg = old.experts[0].marginal
    d = dimension(len(data.genes), width, marg.centers.shape[1], old.info["size"])
    g = SpectralPopulation(marg, pc, width, d, device)
    print("Projection size", d, "Float32 equivalents", g.size, flush=True)
    health = []
    details = {
        "projections": d,
        "code_f32": g.size,
        "delta_f32": old.info["size"],
        "fit": meta,
    }

    seeds = cfg["evaluation"]["seeds"]
    rows = []
    rounds = cfg["evaluation"]["reconstruction_rounds"]

    def collect(label, job):
        scored = job.result()
        for arm, scores in scored.items():
            for i, s in enumerate(seeds):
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
            y = {arm: np.empty((len(seeds), *x.shape), dtype=x.dtype) for arm in ARMS}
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
                for i, s in enumerate(seeds):
                    for arm, out in g.generate(
                        z, len(a), rng(cfg, 48, s, li, j, r)
                    ).items():
                        y[arm][i, r] = out.cpu().numpy()
            for arm, values in y.items():
                y[arm] = values.reshape(-1, *x.shape[1:])

            # Submit moderate-sized CPU chunks to the unchanged evaluator.
            def score(y, x, active):
                chunks = {arm: [] for arm in y}
                for start in range(0, len(x), cfg["audit"]["batch"]):
                    sl = slice(start, start + cfg["audit"]["batch"])
                    d = score_batch(
                        {k: a[sl] for k, a in y.items()}, x[sl], data.stats, active[sl]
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
    return [home / "scores.csv", home / "diagnostics.csv", home / "diagnostic.json"]


def summarize(blocks, arms, seeds, rounds, counts):
    outputs = {k: [] for k in arms}
    for rows, n in zip(blocks, counts, strict=True):
        targets = sorted({d["target"] for d in rows})
        idx = {
            (r["arm"], r["target"], int(r["seed"]), int(r["round"])): r for r in rows
        }
        if (
            not len(targets) == n
            or len(rows) != len(idx)
            or len(idx) != len(seeds) * len(arms) * n * rounds
        ):
            raise ValueError("Unexpected record count")
        for k in arms:
            q = np.array(
                [
                    [float(idx[k, t, s, r][m]) for m in METRICS]
                    for t in targets
                    for s in seeds
                    for r in range(rounds)
                ]
            )
            outputs[k].append(q.reshape(n, len(seeds), rounds, len(METRICS)))
    return {k: aggregate(v) for k, v in outputs.items()}


def report(cfg, names, home, tau):
    summary = summarize(
        [read_rows(home / name / "scores.csv") for name in names],
        ARMS,
        cfg["evaluation"]["seeds"],
        cfg["evaluation"]["reconstruction_rounds"],
        cfg["dataset"]["conditions"],
    )
    summary["tau"] = tau
    rows = [
        dict(arm=k, **dict(zip(METRICS, v.tolist(), strict=True)))
        for k, v in summary.items()
    ]
    save_rows(home / "scores.csv", rows)
    atomic_json_save(rows, home / "results.json")
    print(rows)
