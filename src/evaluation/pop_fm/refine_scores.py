"""Score all generated populations against the corresponding fixed inputs X."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.evaluation.pop_fm.bootstrap.pop_bootstrap import METRICS
from src.evaluation.pop_fm.pop_fm_eval import METRIC_FIELDS, ReconstructionEvaluator
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


def score_batch(outputs, x, stats, eligible):
    active = np.ptp(x[:, :, stats["selected"]], axis=1) > 0
    np.testing.assert_array_equal(eligible, active)
    result = {}
    for group, pred in outputs.items():
        if pred.shape != x.shape or (pred < 0).any() or not np.isfinite(pred).all():
            raise ValueError(f"Invalid reconstruction in {group}")
        # The historical scorer calls its reference argument y. Here it is always X.
        values = ReconstructionEvaluator.score(pred, y=x, stats=stats)
        arr = np.stack([values[METRIC_FIELDS[m][0]] for m in METRICS], axis=1)
        allowed = np.zeros_like(arr, dtype=bool)
        allowed[:, METRICS.index("corr_rmse")] = active.sum(1) < 2
        if not np.array_equal(np.isnan(arr), allowed) or np.isinf(arr).any():
            raise ValueError("Invalid errors")
        result[group] = arr
    return result


@torch.inference_mode()
def evaluate(model, data, cfg, seed, dest, device):
    model.eval()
    rows = []
    batch = cfg["generation"]["batch_size"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for li, line in enumerate(data.lines):
            si = line.draws.seeds.index(seed)
            for ci, condition in enumerate(line.draws.conditions):
                pending = []
                ids = line.draws.input_ids[ci]
                for start in range(0, len(ids), batch):
                    sl = slice(start, start + batch)
                    x = line.x[ids[sl]]
                    noise = None
                    if data.shared_noise:
                        noise = torch.from_numpy(
                            line.draws.noise[ci, sl, si].copy()
                        ).to(device)
                    y = model.generate(
                        torch.from_numpy(x).to(device), noise, [1, seed, li, ci, start]
                    )
                    outputs = {
                        key: tensor.float().cpu().numpy() for key, tensor in y.items()
                    }
                    pending.append(
                        (
                            start,
                            pool.submit(
                                score_batch,
                                outputs,
                                x,
                                line.stats,
                                line.eligible[ci, sl],
                            ),
                        )
                    )
                for start, task in pending:
                    for group, values in task.result().items():
                        for r, arr in enumerate(values, start):
                            rows.append(
                                [group, line.name, condition, seed, r, *arr.tolist()]
                            )
            print(f"Scored {line.name} seed={seed}", flush=True)
    path = dest / "scores.csv"
    with path.with_suffix(".tmp").open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["group", "line", "condition", "seed", "round", *METRICS])
        w.writerows(rows)
    path.with_suffix(".tmp").replace(path)
    return checksum(path)


def aggregate(values):
    """Each line has its own number of conditions. Never pool unweighted rows."""
    parts = []
    for a in values:
        if a.ndim != 4 or a.shape[-1] != len(METRICS):
            raise ValueError("Expected condition, seed, round and metric axes")
        parts.append(np.nanmean(a, axis=2).mean(axis=1).mean(axis=0))
    result = np.mean(parts, axis=0)
    if not np.isfinite(result).all():
        raise ValueError("Invalid summary")
    return result


def summarize(data, cfg, out, fingerprint):
    seeds = cfg["shared"]["seeds"]
    rounds = cfg["evaluation"]["reconstruction_rounds"]
    values = {}
    runs = {}
    for seed in seeds:
        dest = out / "runs" / f"seed_{seed}"
        record = json.loads((dest / "done.json").read_text())
        path = dest / "scores.csv"
        if (
            record["experiment_id"] != fingerprint
            or checksum(path) != record["scores"]
            or checksum(dest / "best.pt") != record["checkpoint"]
        ):
            raise ValueError("Incompatible or incomplete run")
        runs[seed] = record
        with path.open() as f:
            for row in csv.DictReader(f):
                key = (
                    row["line"],
                    row["condition"],
                    int(row["seed"]),
                    int(row["round"]),
                )
                block = values.setdefault(row["group"], {})
                if key in block or key[2] != seed:
                    raise ValueError("Unexpected or duplicate row")
                block[key] = [float(row[m]) for m in METRICS]
    if set(values) != set(cfg["variant"].get("groups", ["pop"])):
        raise ValueError("Unexpected reconstruction groups")
    results = {}
    for group, block in values.items():
        arrays = []
        for line in data.lines:
            rows = [
                block.pop((line.name, c, s, r))
                for c in line.draws.conditions
                for s in seeds
                for r in range(rounds)
            ]
            arrays.append(
                np.array(rows).reshape(
                    len(line.draws.conditions), len(seeds), rounds, -1
                )
            )
        if block:
            raise ValueError("Unexpected scores outside the fixed cohort")
        results[group] = aggregate(arrays).tolist()
    results["tau"] = data.tau.tolist()
    folder = Path(out) / "summary"
    folder.mkdir(exist_ok=True)
    with (folder / "metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", *METRICS])
        for key, arr in results.items():
            w.writerow([key, *arr])
    atomic_json_save(
        {
            "metrics": list(METRICS),
            "scores": results,
            "runs": runs,
            "draws_id": data.draws_id,
            "references_id": data.references_id,
            "data_id": data.data_id,
        },
        folder / "results.json",
    )
    print((folder / "metrics.csv").read_text(), flush=True)
