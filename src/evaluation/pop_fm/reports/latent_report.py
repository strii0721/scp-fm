"""Recall@1 by nested sample size, with one test on the full group size."""

import json
from collections import defaultdict

import numpy as np

from src.cli.pop_fm.eval_pop_fm import write_csv
from src.cli.pop_fm.run_pop_fm_val import job_id
from src.evaluation.pop_fm.metrics.pop_stats import group_average, target_bootstrap
from src.evaluation.pop_fm.pop_latent import nearest_weights
from src.utils.io import atomic_json_save


def permutation_test(blocks, repetitions, seed):
    """Use one permutation per fold/line for all its rounds and training seeds.

    A block is the mean fractional nearest-neighbor matrix. Averaging across
    repeated measurements commutes with selecting any fixed permutation.
    """
    sizes = defaultdict(int)
    for (_, line), block in blocks.items():
        if block.shape[0] != block.shape[1] or not np.allclose(block.sum(1), 1):
            raise ValueError("Invalid nearest-neighbor weights")
        sizes[line] += len(block)
    if repetitions < 1 or not blocks:
        raise ValueError("Missing permutations or candidate blocks")
    rng = np.random.default_rng(seed)
    null = np.zeros(repetitions)
    observed = 0.0
    for (_, line), block in sorted(blocks.items()):
        rows = np.arange(len(block))
        # Rows are independent permutations; column i gives the candidate
        # assigned label i. A shared permutation is used for the whole block.
        columns = rng.permuted(np.broadcast_to(rows, (repetitions, len(rows))), axis=1)
        denominator = sizes[line] * len(sizes)
        observed += float(block.trace()) / denominator
        null += block[rows, columns].sum(axis=1) / denominator
    exceedances = int((null >= observed - 1e-12).sum())
    return {
        "observed": observed,
        "permutations": repetitions,
        "exceedances": exceedances,
        "p": (1 + exceedances) / (1 + repetitions),
    }, null


def latent_report(cfg, root, dest, manifest):
    ev = cfg["evaluation"]
    lines = [entry["name"] for entry in manifest["datasets"]]
    control = cfg["preprocess"]["control_label"]
    blocks, rows = {}, []
    for case in cfg["cases"]:
        labels = {
            entry["name"]: sorted(set(entry["reports"][case]["candidates"]) - {control})
            for entry in manifest["datasets"]
        }
        for seed in cfg["seeds"]:
            path = root / job_id((case, seed, "pop")) / "scores.json"
            scores = json.loads(path.read_text())
            expected = {(l, n, r) for l in lines for n in ev["sizes"] for r in range(ev["repeats"])}
            for item in scores:
                line, n, r = item["line"], item["cells"], item["repeat"]
                key = (line, n, r)
                if key not in expected or item["labels"] != labels[line]:
                    raise ValueError(f"Invalid candidates or duplicate round in {path}")
                expected.remove(key)
                k = len(labels[line])
                weights = nearest_weights(item["distances"])
                if (
                    k < 2
                    or weights.shape != (k, k)
                    or not np.array_equal(weights.diagonal(), item["hits"])
                ):
                    raise ValueError(f"Invalid retrieval scores in {path}")
                if n == cfg["cells"]:
                    blocks.setdefault((case, line), np.zeros((k, k)))
                    blocks[case, line] += weights
                for i, label in enumerate(labels[line]):
                    score = float(weights[i, i])
                    rows.append(
                        {
                            "case": case,
                            "line": line,
                            "condition": label,
                            "seed": seed,
                            "repeat": r,
                            "cells": n,
                            "candidates": k,
                            "recall_at_1": score,
                            "chance": 1 / k,
                            "gap": score - 1 / k,
                        }
                    )
            if expected:
                raise ValueError(f"Incomplete retrieval matrix set in {path}")
    for matrix in blocks.values():
        matrix /= len(cfg["seeds"]) * ev["repeats"]
    fields = ["recall_at_1", "chance", "gap"]
    keys = ["cells", "line", "condition", "case"]
    seeds = group_average(rows, keys + ["seed"], fields)
    conditions = group_average(seeds, keys, fields)
    by_line = group_average(conditions, ["cells", "line"], fields)
    overall = group_average(by_line, ["cells"], fields)
    test, null = permutation_test(blocks, ev["permutations"], [ev["seed"], 31])
    samples = {"permutations": null}
    for entry in overall:
        n = entry["cells"]
        result = target_bootstrap(
            [r for r in conditions if r["cells"] == n], "gap", lines, ev["bootstrap"], ev["seed"]
        )
        samples[f"gap_{n}"] = result.pop("bootstrap")
        entry["ci_low"], entry["ci_high"] = result["ci"]
        entry["n_targets"] = result["n_targets"]
        entry["n_conditions"] = result["n_conditions"]
        if n == cfg["cells"]:
            if not np.isclose(entry["recall_at_1"], test["observed"], rtol=0, atol=1e-12):
                raise ValueError("Different retrieval weights in permutation test")
            test["supported"] = entry["gap"] > 0 and test["p"] < ev["alpha"]
            test["alpha"] = ev["alpha"]
            test["cells"] = n
    for name, table in [
        ("draws", rows),
        ("seeds", seeds),
        ("conditions", conditions),
        ("cell_lines", by_line),
        ("overall", overall),
    ]:
        write_csv(dest / f"{name}.csv", table)
    np.savez_compressed(dest / "resampling.npz", **samples)
    summary = {"records": len(rows), "overall": overall, "test": test}
    atomic_json_save(summary, dest / "summary.json")
    return summary
