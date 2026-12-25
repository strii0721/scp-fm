"""Separate differential expression detection, ranking, and shared mean error."""

import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.metrics import average_precision_score

from src.evaluation.pop_diagnosis import (
    Sample,
    comparison,
    condition_samples,
    de,
    decode,
    destination,
    encode,
    interval,
    read_rows,
    save_rows,
)
from src.utils.io import atomic_json_save

ARMS = ("B", "C", "D", "B512", "A")
METRICS = (
    "K",
    "ov100",
    "sig100",
    "ov200",
    "ap",
    "r_delta",
    "ov100_valid",
    "not_significant",
    "below_rank",
    "delta_mse",
    "bias_cos",
    "zeros_top100",
)


def metrics(truth, pred):
    """Use the same measured genes as denominator in all candidate arms."""
    size = len(truth.q)
    labels = np.zeros(size, dtype=np.int8)
    labels[truth.top] = 1
    ap = None
    if 0 < truth.count < size:
        ap = float(
            average_precision_score(labels, -np.log10(np.clip(pred.q, 1e-10, 1.0)))
        )
    overlap, detected = comparison(truth, pred, 100)
    corr = None
    if np.ptp(truth.delta) > 0 and np.ptp(pred.delta) > 0:
        corr = float(pearsonr(truth.delta, pred.delta).statistic)
    return {
        "K": pred.count,
        "ov100": overlap,
        "sig100": detected,
        "ov200": comparison(truth, pred, 200)[0],
        "ap": ap,
        "r_delta": corr,
        "ov100_valid": overlap if detected is not None else None,
        "not_significant": None if detected is None else 1 - detected,
        "below_rank": None if detected is None else detected - overlap,
        "delta_mse": np.mean((pred.delta.astype(float) - truth.delta) ** 2),
        "bias_cos": None,
        "zeros_top100": int(np.isinf(pred.log_fc[pred.top[:100]]).sum()),
    }


def cosine(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else None


@torch.inference_mode()
def evaluate(cfg, data, model, seed, device, out):
    settings = cfg["evaluation"]
    alpha = settings["fdr"]
    control = data.x[data.c2]
    C = Sample.from_cells(control, device)
    pc = encode(model, control, device)
    targets = sorted(data.test)
    real = []
    latent = []
    refs = []
    for name in targets:
        x = data.x[data.test[name]]
        real.append(Sample.from_cells(x, device))
        latent.append(encode(model, x, device))
        refs.append(de(real[-1], C, alpha))
    rows = []
    # Kept per comparison so the full top-k audit can be repeated without cells.
    packed = []
    top = []
    top_fc = []
    shifts = []
    ctrl_shift = []
    for r in range(settings["rounds"]):
        generated_c = decode(model, pc, cfg, seed, r, len(targets), len(control))
        Chat = Sample.from_cells(generated_c, device)
        bc = Chat.stats[0] - C.stats[0]
        ctrl_shift.append(bc)
        for j, name in enumerate(targets):
            n = len(data.test[name])
            X, P, A = real[j], latent[j], refs[j]
            Xhat = Sample.from_cells(decode(model, P, cfg, seed, r, j, n), device)
            bx = Xhat.stats[0] - X.stats[0]
            shifts.append(bx)
            # The two generated sizes have the same Gaussian prefix and identical P.
            alt = Sample.from_cells(
                decode(model, P, cfg, seed, r, j, settings["comparison_cells"]), device
            )
            groups = {
                "B": de(Xhat, C, alpha),
                "C": de(X, Chat, alpha),
                "D": de(Xhat, Chat, alpha),
                "B512": de(alt, C, alpha),
                "A": A,
            }
            for arm, pred in groups.items():
                row = metrics(A, pred)
                if arm == "D":
                    row["bias_cos"] = cosine(bx, bc)
                count = settings["comparison_cells"] if arm == "B512" else n
                rows.append(
                    {
                        "round": r,
                        "target": name,
                        "arm": arm,
                        "cells": count,
                        "truth_K": A.count,
                        **row,
                    }
                )
                packed.append(np.packbits(pred.q < alpha))
                k = min(200, pred.count)
                top.append(np.pad(pred.top[:k], (0, 200 - k), constant_values=-1))
                top_fc.append(np.pad(pred.log_fc[pred.top[:k]], (0, 200 - k)))
        print("Scored", r + 1, "of", settings["rounds"], "rounds", flush=True)
    save_rows(out / "results.csv", rows)
    np.savez_compressed(
        out / "rankings.npz",
        targets=targets,
        genes=data.genes,
        significant=packed,
        top200=np.asarray(top, dtype=np.int16),
        log_fc=top_fc,
        bias_x=shifts,
        bias_control=ctrl_shift,
    )


def _cube(rows, rounds, targets):
    keys = [(int(v["round"]), v["target"], v["arm"]) for v in rows]
    if keys != [(r, y, arm) for r in range(rounds) for y in targets for arm in ARMS]:
        raise ValueError("Missing, shuffled or duplicated evaluation")
    values = np.array(
        [[float(v[k]) if v[k] != "" else np.nan for k in METRICS] for v in rows]
    )
    return values.reshape(rounds, len(targets), len(ARMS), len(METRICS))


def average(x, axis):
    n = np.isfinite(x).sum(axis=axis)
    return np.divide(
        np.nansum(x, axis=axis), n, out=np.full(n.shape, np.nan), where=n > 0
    )


def _values(v):
    return {
        k: None if not np.isfinite(t) else t for k, t in zip(METRICS, v, strict=True)
    }


def summarize(cfg, root, arms):
    table = []
    seeds = []
    per_target = []
    audit = []
    summary = {}
    data = {}
    targets = None
    for loss, seed in arms:
        path = destination(root, loss, seed)
        rows = read_rows(path / "results.csv")
        if targets is None:
            targets = sorted({v["target"] for v in rows})
        cube = _cube(rows, cfg["evaluation"]["rounds"], targets)
        data.setdefault(loss, []).append(cube)
        for arm, values in zip(ARMS, average(average(cube, 1), 0), strict=True):
            seeds.append({"loss": loss, "seed": seed, "arm": arm, **_values(values)})
        with np.load(path / "rankings.npz") as a:
            flags = np.unpackbits(a["significant"], axis=1, count=len(a["genes"]))
            np.testing.assert_array_equal(flags.sum(1), cube[:, :, :, 0].ravel())
            for ids, mask in zip(a["top200"], flags, strict=True):
                selected = ids[ids >= 0]
                if (
                    len(selected) != min(200, mask.sum())
                    or not mask[selected].all()
                    or len(np.unique(selected)) != len(selected)
                ):
                    raise ValueError("Inconsistent DE ranks")
    ix = condition_samples(cfg, len(targets))
    for loss, arrays in data.items():
        # seed, round, target, comparison arm, metric
        stack = np.stack(arrays)
        means = average(average(average(stack, 2), 1), 0)
        target_means = average(average(stack, 0), 0)
        truth = stack[:, :, :, ARMS.index("A"), 0]
        np.testing.assert_array_equal(truth, np.broadcast_to(truth[0, 0], truth.shape))
        for j, arm in enumerate(ARMS):
            table.append({"loss": loss, "arm": arm, **_values(means[j])})
            for name, v in zip(targets, target_means[:, j, :], strict=True):
                per_target.append(
                    {"loss": loss, "arm": arm, "target": name, **_values(v)}
                )
            for k, m in enumerate(METRICS):
                if m == "bias_cos" and arm != "D":
                    continue
                audit.append(
                    {
                        "loss": loss,
                        "arm": arm,
                        "metric": m,
                        "defined": int(np.isfinite(stack[:, :, :, j, k]).sum()),
                        "total": int(truth.size),
                    }
                )
        report = {
            "zero_DE": [k for k, n in zip(targets, truth[0, 0], strict=True) if not n]
        }
        for m in (
            "ov100",
            "ov200",
            "sig100",
            "ap",
            "r_delta",
            "delta_mse",
            "not_significant",
            "below_rank",
        ):
            k = METRICS.index(m)
            diffs = (
                stack[:, :, :, ARMS.index("D"), k] - stack[:, :, :, ARMS.index("B"), k]
            )
            by_target = average(average(diffs, 0), 0)
            estimates = average(by_target[ix], 1)
            report[m] = {
                "D_minus_B": float(np.nanmean(by_target)),
                "interval": interval(estimates[np.isfinite(estimates)]),
                "n_positive": int((by_target > 0).sum()),
                "n_valid": int(np.isfinite(by_target).sum()),
                "diff_by_seed": average(average(diffs, 2), 1).tolist(),
            }
        summary[loss] = report
    save_rows(root / "scores.csv", table)
    save_rows(root / "seeds.csv", seeds)
    save_rows(root / "by_target.csv", per_target)
    save_rows(root / "coverage.csv", audit)
    atomic_json_save(summary, root / "paired.json")
    print(table, summary)
