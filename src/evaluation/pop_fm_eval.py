"""Paired distributional reconstruction in log-normalized expression space, Pop-FM §4.3."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.cli.run_pop_fm_val import job_id
from src.utils.io import atomic_json_save

METRICS = (
    "sw2",
    "centered_sw2",
    "mean_mae",
    "variance_mae",
    "zero_mae",
    "corr_rmse",
    "constant_fraction",
    "reference_constant_fraction",
)
COMPARISONS = (
    ("generated_input", "generated", "input"),
    ("generated_holdout", "generated", "holdout"),
    ("observed", "input", "holdout"),
    ("background", "background", "holdout"),
)


def features(cells, stats):
    """Compute sorted one-dimensional projections and gene-level statistics per batch."""
    if not np.isfinite(cells).all() or cells.ndim != 3 or cells.shape[1] < 2:
        raise ValueError("Expected batches of at least two finite expression vectors")
    pcs = (cells - stats["mean"]) @ stats["components"].T
    projections = np.sort(pcs.astype(np.float64) @ stats["directions"], axis=1)
    x = cells[..., stats["selected"]].astype(np.float64)
    mean = x.mean(axis=1)
    centered = x - mean[:, None, :]
    squared = np.sum(centered**2, axis=1)
    valid = np.ptp(x, axis=1) > 0
    unit = centered / np.sqrt(np.where(valid, squared, 1.0))[:, None, :]
    unit *= valid[:, None, :]
    correlation = unit.transpose(0, 2, 1) @ unit
    i, j = np.triu_indices(x.shape[-1], k=1)
    return {
        "projections": projections,
        "mean": mean,
        "variance": squared / (x.shape[1] - 1),
        "zero": np.mean(x == 0, axis=1),
        "corr": correlation[:, i, j],
        "pairs": valid[:, i] & valid[:, j],
        "constant": (~valid).mean(1),
        "pcs": pcs,
    }


def compare(u, v):
    delta = u["projections"] - v["projections"]
    centered = delta - delta.mean(axis=1, keepdims=True)
    result = {
        "sw2": np.sqrt((delta**2).mean(axis=(1, 2))),
        "centered_sw2": np.sqrt((centered**2).mean(axis=(1, 2))),
    }
    for key in ("mean", "variance", "zero"):
        result[key + "_mae"] = np.mean(np.abs(u[key] - v[key]), axis=1)
    # Only the reference determines which pairs count. Constant generated genes
    # receive correlation zero for these pairs; do not drop them from the score.
    mask = v["pairs"]
    count = mask.sum(axis=1)
    ss = (((u["corr"] - v["corr"]) ** 2) * mask).sum(axis=1)
    result["corr_rmse"] = np.sqrt(
        np.divide(ss, count, out=np.full_like(ss, np.nan), where=count > 0)
    )
    result.update(constant_fraction=u["constant"], reference_constant_fraction=v["constant"])
    return result


def mean_valid(values):
    finite = [x for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(finite)) if finite else None


@torch.inference_mode()
def evaluate(model, data, cfg, seed, dest, device, *, paired_draws=None):
    """Allow only X and fresh Gaussian noise through the model, never Y or its labels."""
    model.eval()
    ev = cfg["evaluation"]
    n, repeats = data.cells, ev["repeats"]
    rows, examples, draws = [], {}, {}
    for li, line in enumerate(data.lines):
        with np.load(line.stats_path) as file:
            stats = dict(file)
        labels = sorted(line.valid)[:1] if cfg["smoke"] else sorted(line.test)
        for j, label in enumerate(labels):
            key = f"line{li}_condition{j}"
            stream = [ev["seed"], seed, data.case_index, li, j, int(cfg["smoke"])]
            rng = np.random.default_rng(stream + [10])
            z_rng = np.random.default_rng(stream + [20])
            if paired_draws is None:
                ids = line.evaluation_indices(label, n, repeats, rng, cfg["smoke"])
            else:
                # EXP_004: X and Y are the exact original draws from EXP_003.
                original = paired_draws[key][:, :repeats]
                if original.shape != (2, repeats, n):
                    raise ValueError(f"Invalid paired sample shape for {key}")
                background = [line.background_indices(n, rng) for _ in range(repeats)]
                ids = np.stack([*original, background])
            draws[key] = ids
            digest = hashlib.sha256(ids.tobytes())
            for start in range(0, repeats, ev["batch_size"]):
                sl = slice(start, start + ev["batch_size"])
                x = line.x[ids[0, sl]]
                z = z_rng.standard_normal(x.shape, dtype=np.float32)
                digest.update(memoryview(z))
                y_hat = (
                    model.reconstruct_from_population(
                        torch.from_numpy(x).to(device),
                        n,
                        ev["ode_steps"],
                        ev["ode_method"],
                        noise=torch.from_numpy(z).to(device),
                    )
                    .cpu()
                    .numpy()
                )
                sample = {
                    "input": x,
                    "generated": y_hat,
                    "holdout": line.x[ids[1, sl]],
                    "background": line.x[ids[2, sl]],
                }
                feat = {k: features(v, stats) for k, v in sample.items()}
                if start == 0:
                    examples[key] = np.stack([feat[k]["pcs"][0] for k in sample])
                for name, u, v in COMPARISONS:
                    values = compare(feat[u], feat[v])
                    for r in range(len(x)):
                        metrics = {
                            k: (float(a[r]) if np.isfinite(a[r]) else None)
                            for k, a in values.items()
                        }
                        if metrics["sw2"] is None:
                            raise FloatingPointError("Non-finite SW2")
                        rows.append(
                            dict(
                                case=data.case,
                                line=line.name,
                                condition=label,
                                control=label == line.control,
                                repeat=start + r,
                                comparison=name,
                                sample_key=key,
                                **metrics,
                            )
                        )
            for row in rows[-len(COMPARISONS) * repeats :]:
                row["paired_hash"] = digest.hexdigest()
        print(f"{data.case} {line.name}: scored {len(labels)} conditions", flush=True)
    np.savez_compressed(dest / "draws.npz", **draws)
    np.savez_compressed(dest / "example_pca.npz", **examples)
    atomic_json_save(rows, dest / "scores.json")
    return mean_valid(
        r["sw2"] for r in rows if r["comparison"] == "generated_holdout" and not r["control"]
    )


def group_average(rows, keys, fields=METRICS):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in keys)].append(row)
    out = []
    for group, members in sorted(buckets.items()):
        record = dict(zip(keys, group))
        record.update({key: mean_valid(member[key] for member in members) for key in fields})
        out.append(record)
    return out


def paired_bootstrap(condition_rows, repetitions, seed):
    """Resample targets, not repeated cells, and preserve equal cell-line weighting."""
    by_condition = defaultdict(dict)
    for row in condition_rows:
        if row["comparison"] == "generated_holdout" and not row["control"] and row["split"] == "B":
            by_condition[(row["condition"], row["line"])][row["method"]] = row["sw2"]
    targets = sorted({t for t, _ in by_condition})
    lines = sorted({l for _, l in by_condition})
    x = np.full((len(targets), len(lines)), np.nan)
    for (t, l), methods in by_condition.items():
        x[targets.index(t), lines.index(l)] = methods["pop"] - methods["nonlinear"]
    if not x.size or np.any(~np.isfinite(x).any(0)):
        raise ValueError("No matched perturbation scores")
    rng = np.random.default_rng(seed)
    values = []
    rejected = 0
    while len(values) < repetitions:
        sample = x[rng.integers(len(x), size=len(x))]
        if not np.isfinite(sample).any(axis=0).all():
            rejected += 1
            continue
        values.append(np.nanmean(sample, axis=0).mean())
    return {
        "n_targets": len(targets),
        "n_conditions": len(by_condition),
        "lines": lines,
        "sw2_pop_minus_nonlinear": np.nanmean(x, axis=0).mean(),
        "ci": np.quantile(values, [0.025, 0.975]).tolist(),
        "repetitions": repetitions,
        "resampled_empty_lines": rejected,
        "bootstrap": values,
    }


def real_report(cfg, root: Path, dest: Path, *, manifest=None):
    from src.cli.eval_pop_fm import write_csv

    rows, matches = [], {}
    for case in cfg["cases"]:
        for seed in cfg["seeds"]:
            for method in cfg["methods"]:
                path = root / job_id((case, seed, method)) / "scores.json"
                scores = json.loads(path.read_text())
                for r in scores:
                    key = (case, seed, r["line"], r["condition"], r["repeat"], r["comparison"])
                    check = (r["paired_hash"],)
                    if r["comparison"] in {"observed", "background"}:
                        check += tuple(r[k] if r[k] is not None else np.nan for k in METRICS)
                    match = matches.setdefault(key, {})
                    previous = next(iter(match.values()), check)
                    if (
                        method in match
                        or check[0] != previous[0]
                        or not np.allclose(
                            check[1:], previous[1:], rtol=1e-5, atol=2e-6, equal_nan=True
                        )
                    ):
                        raise ValueError(f"Unpaired or duplicated score {key}")
                    match[method] = check
                    r.update(method=method, seed=seed, split=case[0])
                    rows.append(r)
    if any(set(m) != set(cfg["methods"]) for m in matches.values()):
        raise ValueError("Incomplete method coverage")
    reps = cfg["evaluation"]["repeats"]
    if not cfg["smoke"]:
        if manifest is None:
            manifest = json.loads((root.parent / "data/manifest.json").read_text())
        expected = {
            (case, seed, entry["name"], target, rep, comparison)
            for case in cfg["cases"]
            for seed in cfg["seeds"]
            for entry in manifest["datasets"]
            for target in entry["reports"][case]["candidates"]
            for rep in range(reps)
            for comparison, _, _ in COMPARISONS
        }
        if set(matches) != expected:
            raise ValueError("Incomplete scores or an unexpected test condition")
    keys = ["split", "method", "comparison", "control"]
    by_seed = group_average(rows, keys + ["line", "condition", "case", "seed"])
    condition = group_average(by_seed, keys + ["line", "condition"])
    by_line = group_average(condition, keys + ["line"])
    overall = group_average(by_line, keys)
    for name, table in [
        ("draws", rows),
        ("seeds", by_seed),
        ("conditions", condition),
        ("cell_lines", by_line),
        ("overall", overall),
    ]:
        write_csv(dest / f"{name}.csv", table)
    ev = cfg["evaluation"]
    primary = paired_bootstrap(condition, ev["bootstrap"], ev["seed"])
    np.save(dest / "bootstrap.npy", primary.pop("bootstrap"))
    atomic_json_save(
        {"overall": overall, "primary": primary, "records": len(rows)}, dest / "summary.json"
    )
