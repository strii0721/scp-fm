"""Full-input population reconstruction compared with same-size resampling."""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr

from src.evaluation.pop_fm.pop_reference import _correlation
from src.evaluation.pop_fm.reconstruction.pop_diagnosis import (
    Sample,
    comparison,
    condition_samples,
    de,
    interval,
    moments,
    read_rows,
    rng,
    save_rows,
)
from src.preprocess.pop_fm.cache import code_id, digest, exclusive
from src.utils.io import atomic_json_save

FIELDS = (
    "K",
    "control_zero",
    "zero",
    "mu",
    "variance",
    "corr",
    "ov100",
    "sig100",
    "both_zero",
    "r_delta",
)
POSITIVE = {"ov100", "sig100", "r_delta"}
RATIOS = {"mu": "ref_mu", "variance": "ref_variance"}


def score_key(cfg, fit):
    return digest(
        [
            fit,
            cfg["evaluation"],
            code_id(
                "evaluation/pop_fm/reconstruction/pop_diagnosis.py",
                "evaluation/pop_fm/reconstruction/decoder_benchmark.py",
                "evaluation/pop_fm/pop_reference.py",
            ),
        ]
    )


def train_reference(data, genes):
    names = sorted(set(data.train) - {"control"})
    sums = np.zeros(len(data.genes))
    sqs = np.zeros_like(sums)
    total = 0
    stats = []
    for key in names:
        x = data.x[data.train[key]]
        sums += x.sum(0, dtype=np.float64)
        sqs += np.square(x, dtype=np.float64).sum(0)
        total += len(x)
        stats.append(moments(x)[:2])
    var = sqs / total - (sums / total) ** 2
    hv = np.argsort(-var, kind="stable")[:genes]
    return hv, np.mean(stats, 0, dtype=np.float64)


def corr_rmse(x, y, hv, device):
    # Only genes varying in the measured cells determine eligibility.
    def matrix(a):
        return _correlation(
            torch.tensor(a[:, hv], device=device, dtype=torch.float64)[None]
        )

    xx, ok = matrix(x)
    yy, _ = matrix(y)
    a, b = torch.triu_indices(len(hv), len(hv), offset=1, device=device)
    use = ok[0, a] & ok[0, b]
    return (xx[0, a, b] - yy[0, a, b])[use].square().mean().sqrt().item()


def task_metrics(x, y, ref, actual, c, hv, train, alpha, device):
    truth = de(ref, c, alpha)
    pred = de(actual, c, alpha)
    ov, sig = comparison(truth, pred, 100)
    k = min(truth.count, 100)
    if k == 0:
        raise ValueError("Undefined reference for the registered top genes")
    absent = (ref.stats[0] == 0) & (c.stats[0] == 0)
    diff = actual.stats.astype(float) - ref.stats
    base = train - ref.stats[:2]
    return {
        "zero": np.mean(abs(diff[2])),
        "mu": np.mean(diff[0] ** 2),
        "variance": np.mean(diff[1] ** 2),
        "ref_mu": np.mean(base[0] ** 2),
        "ref_variance": np.mean(base[1] ** 2),
        "corr": corr_rmse(x, y, hv, device),
        "ov100": ov,
        "sig100": sig,
        "both_zero": absent[pred.top[:k]].sum() / k,
        "r_delta": pearsonr(truth.delta, pred.delta).statistic,
        "n": len(x),
        "m": k,
        "truth_K": truth.count,
        "called": pred.count,
        "boundary_tie": int(pred.count > k and np.isinf(pred.log_fc[pred.top[k]])),
        "absent_positive": float((actual.stats[0, absent] > 0).mean())
        if absent.any()
        else 0.0,
        "inf_count": int(np.isinf(pred.log_fc[pred.top[:k]]).sum()),
    }, pred.top[:k]


def control_draw(data, cfg, r):
    a, b = data.c1, data.c2
    if r:
        ids = rng(cfg, 2, r).permutation(np.r_[a, b])
        a, b = ids[: len(a)], ids[len(a) :]
    return data.x[a], data.x[b]


def reconstruct(cfg, model, x, seed, r, j, device, *, control=False):
    if model is None:
        g = rng(cfg, 3, r) if control else rng(cfg, 4, r, j)
        return x[g.integers(len(x), size=len(x))]
    ctx = model.context(torch.tensor(x, device=device)[None])
    noise = rng(cfg, 1, 1, seed, r, j).standard_normal((1, *x.shape), dtype=np.float32)
    y = model(ctx, torch.tensor(noise, device=device))
    if y.shape != noise.shape:
        raise ValueError("Expected a single full population")
    return y[0].cpu().numpy()


@torch.inference_mode()
def evaluate(cfg, data, model, seed, device, path):
    alpha = cfg["evaluation"]["fdr"]
    hv, train = train_reference(data, cfg["evaluation"]["corr_genes"])
    names = sorted(data.test)
    control = Sample.from_cells(data.x[data.c2], device)
    rows = []
    controls = []
    ranks = []
    for r in range(cfg["evaluation"]["rounds"]):
        p, q = control_draw(data, cfg, r)
        fake = reconstruct(cfg, model, p, seed, r, len(names) + 1, device, control=True)
        ps = Sample.from_cells(fake, device)
        ds = de(ps, Sample.from_cells(q, device), alpha)
        controls.append(
            {
                "round": r,
                "K": ds.count,
                "control_zero": float(
                    np.abs(ps.stats[2] - moments(p)[2]).mean(dtype=float)
                ),
            }
        )
        for j, label in enumerate(names):
            x = data.x[data.test[label]]
            y = reconstruct(cfg, model, x, seed, r, j, device)
            values, ids = task_metrics(
                x,
                y,
                Sample.from_cells(x, device),
                Sample.from_cells(y, device),
                control,
                hv,
                train,
                alpha,
                device,
            )
            if not np.isfinite(list(values.values())).all():
                raise ValueError(f"Undefined score for {label}")
            rows.append({"target": label, "round": r, **values})
            ranks.append(np.pad(ids, (0, 100 - len(ids)), constant_values=-1))
        print(
            "scored", r + 1, "of", cfg["evaluation"]["rounds"], controls[-1], flush=True
        )
    save_rows(path / "conditions.csv", rows)
    save_rows(path / "controls.csv", controls)
    np.savez_compressed(
        path / "top.npz",
        top=np.array(ranks, dtype=np.int32),
        targets=names,
        genes=data.genes,
        hv=hv,
    )


def reference(cfg, data, device):
    folder = Path(cfg["tuning"]["shared"]).parent / "resample"
    key = score_key(cfg, digest(data.plan))
    with exclusive(folder / "job.lock"):
        if not (folder / "reference.json").exists():
            evaluate(cfg, data, None, None, device, folder)
            atomic_json_save({"identity": key}, folder / "reference.json")
        if json.loads((folder / "reference.json").read_text())["identity"] != key:
            raise ValueError("Resampling protocol changed")
    return folder


def group_arrays(cfg, folders):
    arrays = defaultdict(list)
    targets = None
    rounds = cfg["evaluation"]["rounds"]
    for path in folders:
        rows = read_rows(path / "conditions.csv")
        ctrl = read_rows(path / "controls.csv")
        if targets is None:
            targets = sorted({x["target"] for x in rows})
        if [(int(x["round"]), x["target"]) for x in rows] != list(
            itertools.product(range(rounds), targets)
        ):
            raise ValueError("Unbalanced targets")
        if [int(x["round"]) for x in ctrl] != list(range(rounds)):
            raise ValueError("Unbalanced control rows")
        for k in (*FIELDS, *RATIOS.values()):
            if k in ("K", "control_zero"):
                values = np.full(len(targets), np.mean([float(x[k]) for x in ctrl]))
            else:
                values = (
                    np.array([float(x[k]) for x in rows]).reshape(rounds, -1).mean(0)
                )
            arrays[k].append(values)
    if len(targets) != cfg["study"]["targets"][-1]:
        raise ValueError("Missing test conditions")
    return {k: np.stack(v) for k, v in arrays.items()}, targets


def aggregate(block, weights):
    result = {}
    for k in FIELDS:
        values = weights @ block[k].T
        if k in RATIOS:
            values = np.sqrt(values / (weights @ block[RATIOS[k]].T))
        result[k] = values
    return result


def report(cfg, root, records):
    reference_dir = Path(cfg["tuning"]["shared"]).parent / "resample"
    key = score_key(
        cfg, digest(json.loads((Path(cfg["study"]["root"]) / "plan.json").read_text()))
    )
    if json.loads((reference_dir / "reference.json").read_text())["identity"] != key:
        raise RuntimeError("Recompute the reference before reporting")
    alt = cfg["alternative"]["name"]
    table = []
    detail = []
    paired = []
    n = cfg["study"]["targets"][-1]
    ix = condition_samples(cfg, n)
    weights = np.stack([np.bincount(x, minlength=n) for x in ix]) / n
    weights = np.vstack([np.ones(n) / n, weights])
    targets = None
    for loss in cfg["study"]["losses"]:
        full = {}
        for arm in (alt, "base", "resample"):
            dirs = (
                [records[arm, loss, s] for s in cfg["seeds"]]
                if arm != "resample"
                else [reference_dir]
            )
            block, names = group_arrays(cfg, dirs)
            if targets is None:
                targets = names
            if names != targets:
                raise ValueError("Mismatched target labels")
            if arm == alt:
                ref_values = {k: block[k][0] for k in RATIOS.values()}
            for k in RATIOS.values():
                np.testing.assert_allclose(
                    block[k],
                    np.broadcast_to(ref_values[k], block[k].shape),
                    rtol=1e-10,
                    atol=1e-12,
                )
            full[arm] = aggregate(block, weights)
            if arm == "resample" and any(t["arm"] == "resample" for t in table):
                continue
            for j, seed in enumerate(cfg["seeds"] if arm != "resample" else [""]):
                detail.append(
                    {
                        "loss": loss if arm != "resample" else "",
                        "arm": arm,
                        "seed": seed,
                        **{k: v[0, j] for k, v in full[arm].items()},
                    }
                )
            table.append(
                {
                    "loss": loss if arm != "resample" else "",
                    "arm": arm,
                    **{k: v[0].mean() for k, v in full[arm].items()},
                }
            )
        for baseline in ("base", "resample"):
            for k in FIELDS:
                diff = full[alt][k] - full[baseline][k]
                summary = diff.mean(1)
                lo, hi = (
                    interval(summary[1:])
                    if k not in ("K", "control_zero")
                    else ("", "")
                )
                paired.append(
                    {
                        "loss": loss,
                        "candidate": alt,
                        "reference": baseline,
                        "metric": k,
                        "delta": summary[0],
                        "lo": lo,
                        "hi": hi,
                        "better_seeds": int(
                            np.sum(diff[0] > 0 if k in POSITIVE else diff[0] < 0)
                        ),
                    }
                )
    save_rows(root / "scores.csv", table)
    save_rows(root / "seeds.csv", detail)
    save_rows(root / "paired.csv", paired)
    print(table, flush=True)
