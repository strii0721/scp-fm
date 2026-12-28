"""Out-of-condition SCP-FM evaluation using the unmodified EXP_020 CellFlow scorer."""

from __future__ import annotations

import csv
import subprocess
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from src.data.epsilon_cellflow import test_query, verified_split
from src.evaluation import cellflow
from src.nn.epsilon_flow import EpsilonVelocity
from src.nn.epsilon_inference import control_state, predicted_leaves
from src.nn.restore_blocks import PopFMBlocks
from src.review.shared import hash_array, mean, read, rows, sample, save, sha, tag


def training_record(cfg, split, seed, dest):
    stamp = read(dest / "trained.json")
    if stamp["run_id"] != tag([cfg, split, seed]):
        raise ValueError("Model identity mismatch")
    for path, expected in stamp["sha"].items():
        if sha(dest / path) != expected:
            raise ValueError(f"Modified fit: {dest}/{path}")
    return stamp


@torch.no_grad()
def generate(cfg, project, split, seed, dest, device):
    """Make all predictions for the split before loading test outcomes for scoring."""
    stamp = training_record(cfg, split, seed, dest)
    path = dest / "predictions.npy"
    saved = dest / "generated.json"
    if saved.exists():
        prior = read(saved)
        if prior["trained"] != tag(stamp) or sha(path) != prior["sha256"]:
            raise ValueError("Stale or modified predictions")
        return
    query, genes, symbols = test_query(cfg, project, split)
    codec = PopFMBlocks.load(dest / "epsilon.npz", device=device)
    state = torch.load(dest / "velocity.pt", map_location=device, weights_only=True)
    if (
        state["codec_sha256"] != stamp["sha"]["epsilon.npz"]
        or state["run_id"] != stamp["run_id"]
        or state["step"] != stamp["best_step"]
        or genes != codec.genes
        or len(query.controls) != codec.capacity
    ):
        raise ValueError("Checkpoint or gene mismatch")
    net = EpsilonVelocity(codec.capacity, len(genes), cfg["sc_fm"]).to(device)
    net.load_state_dict(state["velocity"], strict=True)
    net.eval()
    source = control_state(codec, query)
    # R is a Gram matrix. Record its numerical rank and sign on the unmodified
    # source using exactly the same tolerance as the predicted endpoints.
    eig = torch.linalg.eigvalsh(source[:, : codec.capacity + 1])
    tol = eig.max() * len(eig) * torch.finfo(eig.dtype).eps
    source_stats = {
        "negative_modes": int((eig < -tol).sum()),
        "positive_modes": int((eig > tol).sum()),
        "min_eig_r": eig.min().item(),
        "tolerance": tol.item(),
    }
    # Codes + dictionary store the exact pre-resampling output without 10x duplication.
    tmp = path.with_suffix(".partial.npy")
    outputs = np.lib.format.open_memmap(
        tmp,
        mode="w+",
        dtype="<u2",
        shape=(
            len(query.targets),
            codec.capacity,
            (len(genes) + 1) // 2,
        ),
    )
    metrics = []
    for j, (label, leaves, diag) in enumerate(
        predicted_leaves(
            codec, net, state, source, query.targets, symbols, diagnostics=True
        )
    ):
        outputs[j] = leaves.cpu().numpy()
        metrics.append({"condition": label, **diag})
    if [r["condition"] for r in metrics] != list(query.targets):
        raise ValueError("Incomplete inference")
    outputs.flush()
    del outputs
    tmp.replace(path)
    rows(dest / "endpoints.csv", metrics)
    record = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "trained": tag(stamp),
        "sha256": sha(path),
        "conditions": list(query.targets),
        "inputs": len(query.controls),
        "source_r": source_stats,
        "control_sha": hash_array(query.controls),
        "cells": cfg["evaluation"]["cells"],
        "genes": len(genes),
    }
    save(saved, record)
    print(
        "Inferred",
        split,
        seed,
        len(query.targets),
        "conditions",
        record["sha256"],
        flush=True,
    )


def predict_round(support, centers, names, genes, evaluation, split, seed, r):
    """Draw equal-weight cells from the epsilon reconstruction as in EXP_070."""
    if support.shape != (len(names), evaluation["cells"], (genes + 1) // 2):
        raise ValueError("Incorrect number of prediction rows, cells or genes")
    outputs = {}
    for j, label in enumerate(names):
        selected = sample(
            support[j], evaluation["cells"], [evaluation["seed"], 1, split, seed, r, j]
        )
        outputs[label] = np.ascontiguousarray(
            centers[selected].reshape(len(selected), -1)[:, :genes]
        )
    return outputs


def _score(data, outputs, path, cells):
    path.mkdir(exist_ok=True, parents=True)
    # With explicit predictions the original evaluator only checks these labels.
    # No sampled test input or reference expression is used as a prediction.
    pop = SimpleNamespace(data=data, inputs=[dict.fromkeys(sorted(data.test))])
    return cellflow.evaluate(pop, outputs, path, 0, target_cells=cells)


def score(cfg, project, split, seed, dest):
    stamp = training_record(cfg, split, seed, dest)
    pred = read(dest / "generated.json")
    path = dest / "predictions.npy"
    if tag(stamp) != pred["trained"] or sha(path) != pred["sha256"]:
        raise ValueError("Predictions are not from the selected checkpoint")
    data, _, genes, _, _ = verified_split(cfg, project, split)
    ev = cfg["evaluation"]
    labels = sorted(data.test)
    if pred["conditions"] != labels or pred["control_sha"] != hash_array(
        data.x[data.heldout_controls]
    ):
        raise ValueError("Test set does not match the scored generation")
    codes = np.load(path, mmap_mode="r", allow_pickle=False)
    with np.load(dest / "epsilon.npz", allow_pickle=False) as model:
        centers = model["centers"]
    if seed == cfg["seeds"][0]:
        held = data.x[data.heldout_controls]
        identity = dict.fromkeys(labels, held)
        _score(data, identity, dest.parent / "controls", ev["cells"])
    records = []
    for r in range(ev["rounds"]):
        groups = predict_round(codes, centers, labels, len(genes), ev, split, seed, r)
        folder = dest / f"round_{r:02d}"
        _score(data, groups, folder, ev["cells"])
        records.append(sha(folder / "results.csv"))
        del groups
    save(dest / "scores.json", {"prediction": tag(pred), "rounds": records})
    print(
        "Scored",
        split,
        seed,
        len(labels),
        "conditions x",
        len(records),
        "rounds",
        flush=True,
    )


def check_csv(path, groups, counts, cells):
    with path.open(newline="") as f:
        records = list(csv.DictReader(f))
    if [r["condition"] for r in records] != sorted(groups):
        raise ValueError(f"Missing test condition: {path}")
    for r in records:
        k = r["condition"]
        if (
            int(r["candidate_cells"]) != cells
            or int(r["reference_cells"]) != counts[k]
            or r["group"] != groups[k]
            or not np.isfinite([float(r["r2"]), float(r["e"])]).all()
        ):
            raise ValueError(f"Invalid observation for {k} in {path}")
    return records


def summary(cfg, project, out):
    ev = cfg["evaluation"]
    splits, seeds = cfg["cellflow"]["splits"], cfg["seeds"]
    summary_dir = out / "summary"
    summary_dir.mkdir(exist_ok=True)
    all_paths = {(seed, r): [] for seed in seeds for r in range(ev["rounds"])}
    controls, records, diagnostics, fit_table = [], [], [], []
    tally = Counter()
    source_stats = []
    for split in splits:
        data, fit_rows, _, _, _ = verified_split(cfg, project, split)
        counts = {k: len(ids) for k, ids in data.test.items()}
        folder = out / f"split_{split}"
        controls.append(folder / "controls" / "results.csv")
        check_csv(controls[-1], data.groups, counts, ev["cells"])
        tally.update(data.groups.values())
        for seed in seeds:
            dest = folder / f"seed_{seed}"
            stamp = training_record(cfg, split, seed, dest)
            best = read(dest / "coverage_best.json")
            if (
                best["cells"] != len(fit_rows)
                or set(best["conditions"]) != set(data.train) - {"control"}
                or min(best["conditions"].values()) <= 0
            ):
                raise ValueError("Incomplete fit")
            fit_table.append(
                {
                    k: stamp[k]
                    for k in (
                        "split",
                        "seed",
                        "training_cells",
                        "steps",
                        "best_step",
                        "best_median_r2",
                        "seconds",
                        "peak_gpu_mib",
                        "host",
                        "gpu",
                    )
                }
            )
            code = read(dest / "generated.json")
            source_stats.append(dict(split=split, seed=seed, **code["source_r"]))
            scores = read(dest / "scores.json")
            if (
                tag(stamp) != code["trained"]
                or tag(code) != scores["prediction"]
                or len(scores["rounds"]) != ev["rounds"]
                or sha(dest / "predictions.npy") != code["sha256"]
            ):
                raise ValueError("Invalid provenance")
            with (dest / "endpoints.csv").open(newline="") as f:
                diag = list(csv.DictReader(f))
            if [d["condition"] for d in diag] != sorted(data.test):
                raise ValueError("Missing endpoint")
            diagnostics.extend(dict(split=split, seed=seed, **d) for d in diag)
            for r, h in enumerate(scores["rounds"]):
                path = dest / f"round_{r:02d}" / "results.csv"
                if sha(path) != h:
                    raise ValueError(f"Modified result: {path}")
                rs = check_csv(path, data.groups, counts, ev["cells"])
                records.extend(
                    dict(split=split, seed=seed, round=r, **record) for record in rs
                )
                all_paths[seed, r].append(path)
    pooled = [
        dict(seed=seed, round=r, **cellflow.pooled_scores(paths))
        for (seed, r), paths in all_paths.items()
    ]
    seed_means = [
        {
            "seed": seed,
            **mean(
                [
                    {k: record[k] for k in cellflow.METRICS}
                    for record in pooled
                    if record["seed"] == seed
                ]
            ),
        }
        for seed in seeds
    ]
    scores = mean([{k: r[k] for k in cellflow.METRICS} for r in seed_means])
    groups = {
        "SCP-FM": scores,
        "control": cellflow.pooled_scores(controls),
        "CellFlow": ev["cellflow"],
    }
    table = [
        {"method": method, **{k: group[k] for k in cellflow.METRICS}}
        for method, group in groups.items()
    ]
    rows(summary_dir / "condition_scores.csv", records)
    rows(summary_dir / "training.csv", fit_table)
    rows(summary_dir / "diagnostics.csv", diagnostics)
    rows(summary_dir / "source_diagnostics.csv", source_stats)
    rows(summary_dir / "rounds.csv", pooled)
    rows(summary_dir / "seeds.csv", seed_means)
    rows(summary_dir / "results.csv", table)
    count = sum(tally.values())
    if count != sum(cfg["cellflow"]["test_conditions"]) or len(records) != count * len(
        all_paths
    ):
        raise ValueError("Unexpected number of scores")
    results = {
        "methods": groups,
        "test_records": count,
        "group_counts": dict(tally),
        "models": len(fit_table),
        "condition_scores": len(records),
        "cells_per_prediction": ev["cells"],
        "sources_with_negative_modes": sum(
            d["negative_modes"] > 0 for d in source_stats
        ),
        "endpoints_with_negative_modes": sum(
            int(d["negative_modes"]) > 0 for d in diagnostics
        ),
        "endpoints": len(diagnostics),
        "median_components": float(
            np.median([int(d["positive_components"]) for d in diagnostics])
        ),
        "config": tag(cfg),
    }
    save(summary_dir / "results.json", results)
    print(results)
