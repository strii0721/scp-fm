"""Evaluation for a distribution code with no access to cells at decoding time."""

import itertools
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr

from src.evaluation.pop_fm.reconstruction.decoder_benchmark import (
    control_draw,
    corr_rmse,
    train_reference,
)
from src.evaluation.pop_fm.reconstruction.pop_diagnosis import (
    Sample,
    comparison,
    condition_samples,
    de,
    interval,
    read_rows,
    rng,
    save_rows,
)
from src.utils.io import atomic_json_save

SCORES = (
    "K",
    "zero",
    "mu",
    "variance",
    "corr",
    "sw",
    "ov100",
    "sig100",
    "both_zero",
    "r_delta",
)
POSITIVE = ("ov100", "sig100", "r_delta")
RATIOS = {"mu": "ref_mu", "variance": "ref_variance"}


def projection(cfg, basis, device):
    spec = cfg["evaluation"]
    k = spec["components"]
    v = torch.tensor(basis["components"][:, :k], device=device, dtype=torch.float32)
    a = rng(cfg, 9).standard_normal((k, spec["directions"]))
    return v @ torch.tensor(a / np.linalg.norm(a, axis=0), device=device, dtype=v.dtype)


def sw_centered(x, y, v):
    def ordered(z):
        projected = torch.as_tensor(z, device=v.device) @ v
        return projected.sort(dim=0).values

    d = (ordered(x) - ordered(y)).double()
    return ((d - d.mean(0)) ** 2).mean().sqrt().item()


def metrics(x, y, orig, c, hv, train, alpha, device, proj):
    ref = Sample.from_cells(x, device)
    actual = Sample.from_cells(y, device)
    truth = de(ref, c, alpha)
    pred = de(actual, c, alpha)
    ov, sig = comparison(truth, pred, 100)
    k = min(truth.count, 100)
    absent = (orig[0] == 0) & (c.stats[0] == 0)
    ids = pred.top[:k]
    pair = actual.stats.astype(float) - ref.stats
    base = train - orig[:2]
    r = (
        float(pearsonr(truth.delta, pred.delta).statistic)
        if np.ptp(truth.delta) > 0 and np.ptp(pred.delta) > 0
        else None
    )
    values = {
        "zero": np.mean(abs(pair[2])),
        "mu": np.mean(pair[0] ** 2),
        "variance": np.mean(pair[1] ** 2),
        "ref_mu": np.mean(base[0] ** 2),
        "ref_variance": np.mean(base[1] ** 2),
        "corr": corr_rmse(x, y, hv, device),
        "sw": sw_centered(x, y, proj),
        "ov100": ov,
        "sig100": sig,
        "both_zero": float(absent[ids].sum() / k) if k else None,
        "r_delta": r,
        "n": len(x),
        "m": k,
        "truth_K": truth.count,
        "called": pred.count,
        "absence_violations": int(np.sum((actual.stats[0] > 0) & (orig[0] == 0))),
        "absent_top": int(absent[ids].sum()),
        "inf_count": int(np.isinf(pred.log_fc[ids]).sum()),
    }
    return values, ids


def draw_pair(cfg, x, r, j, seed, control=False):
    # First stream exactly repeats EXP_033's first bootstrap for the first seed.
    extra = [] if seed == cfg["seeds"][0] else [seed]
    gen = rng(cfg, 3, r, *extra) if control else rng(cfg, 4, r, j, *extra)
    return x[gen.integers(len(x), size=len(x))], x[
        rng(cfg, 6, r, j, seed).integers(len(x), size=len(x))
    ]


@torch.inference_mode()
def evaluate(cfg, data, basis, model, arm, seed, device, path):
    from src.evaluation.pop_fm.reconstruction.pop_diagnosis import moments

    path = Path(path)
    names = sorted(data.test)
    hv, train = train_reference(data, cfg["evaluation"]["corr_genes"])
    proj = projection(cfg, basis, device)
    alpha = cfg["evaluation"]["fdr"]
    c = Sample.from_cells(data.x[data.c2], device)
    scores = []
    rank = []
    controls = []

    def get_pair(x, r, j, ctrl=False):
        if arm in ("resample", "pair"):
            drawn, second = draw_pair(cfg, x, r, j, seed, ctrl)
            return (second if arm == "pair" else x), drawn
        code = model.encode(torch.as_tensor(x, device=device))
        # The sampler receives only the fixed-size population code, target size
        # and independent random stream, never expression rows or gene lists.
        y = model.decode(code, len(x), seed, r, j)
        if tuple(y.shape) != x.shape:
            raise ValueError("Incorrect output count")
        return x, y.cpu().numpy()

    for r in range(cfg["evaluation"]["rounds"]):
        a, b = control_draw(data, cfg, r)
        _, fake = get_pair(a, r, len(names) + 1, True)
        if arm == "pair":
            b = b[rng(cfg, 7, r, seed).integers(len(b), size=len(b))]
        calls = de(Sample.from_cells(fake, device), Sample.from_cells(b, device), alpha)
        controls.append(
            {
                "round": r,
                "K": calls.count,
                "control_zero": np.mean(
                    abs(moments(a)[2] - moments(fake)[2]), dtype=float
                ),
            }
        )
        for j, label in enumerate(names):
            orig = data.x[data.test[label]]
            x, y = get_pair(orig, r, j)
            row, top = metrics(x, y, moments(orig), c, hv, train, alpha, device, proj)
            if not np.isfinite([v for v in row.values() if v is not None]).all():
                raise ValueError(f"Non-finite metrics for {label}")
            scores.append({"round": r, "target": label, **row})
            rank.append(np.pad(top, (0, 100 - len(top)), constant_values=-1))
        print(arm, seed, r + 1, controls[-1], flush=True)
    save_rows(path / "conditions.csv", scores)
    save_rows(path / "controls.csv", controls)
    np.savez_compressed(
        path / "top.npz",
        genes=data.genes,
        targets=names,
        hv=hv,
        top=np.asarray(rank, dtype="i4"),
    )


def arrays(cfg, folders):
    targets = None
    out = {k: [] for k in (*SCORES, *RATIOS.values())}
    rounds = cfg["evaluation"]["rounds"]
    for folder in folders:
        rows = read_rows(folder / "conditions.csv")
        ctrl = read_rows(folder / "controls.csv")
        if targets is None:
            targets = sorted({v["target"] for v in rows})
        if [(int(row["round"]), row["target"]) for row in rows] != list(
            itertools.product(range(rounds), targets)
        ):
            raise ValueError("Wrong order, duplicate or missing condition")
        if len(ctrl) != rounds or len(targets) != cfg["study"]["targets"][-1]:
            raise ValueError("Unexpected group count")
        for k, entries in out.items():
            if k == "K":
                v = np.full(len(targets), np.mean([float(x[k]) for x in ctrl]))
            else:
                block = np.array(
                    [float(x[k]) if x[k] else np.nan for x in rows]
                ).reshape(rounds, -1)
                counts = np.isfinite(block).sum(0)
                v = np.divide(
                    np.nansum(block, 0),
                    counts,
                    out=np.full(len(targets), np.nan),
                    where=counts > 0,
                )
            entries.append(v)
    return {k: np.stack(items) for k, items in out.items()}, targets


def summarize(block, weights):
    scores = {}
    for k in SCORES:
        values = block[k]
        ok = np.isfinite(values)
        if k in RATIOS:
            scores[k] = np.sqrt((weights @ values.T) / (weights @ block[RATIOS[k]].T))
        else:
            num = weights @ np.nan_to_num(values).T
            den = weights @ ok.astype(float).T
            scores[k] = np.divide(
                num, den, out=np.full_like(num, np.nan), where=den > 0
            )
        if not np.isfinite(scores[k][0]).all():
            raise ValueError("No eligible conditions")
    return scores


def report(cfg, root, records):
    n = cfg["study"]["targets"][-1]
    ids = condition_samples(cfg, n)
    weights = np.vstack(
        [np.ones(n) / n, np.stack([np.bincount(x, minlength=n) for x in ids]) / n]
    )
    grouped = {}
    detail = []
    result = []
    checks = []
    reference = None
    targets = None
    for name, dirs in records.items():
        block, labels = arrays(cfg, dirs)
        if targets is None:
            targets = labels
        if labels != targets:
            raise ValueError("Different test labels")
        for k in RATIOS.values():
            if reference is None:
                reference = {t: block[t] for t in RATIOS.values()}
            np.testing.assert_allclose(block[k], reference[k], atol=1.0e-10)
        scores = summarize(block, weights)
        grouped[name] = scores
        for j, s in enumerate(cfg["seeds"]):
            detail.append(
                {"arm": name, "seed": s, **{k: v[0, j] for k, v in scores.items()}}
            )
        result.append({"arm": name, **{k: v[0].mean() for k, v in scores.items()}})
        for k in SCORES:
            checks.append(
                {
                    "arm": name,
                    "metric": k,
                    "targets": n,
                    "defined_by_seed": list(
                        np.isfinite(block[k]).sum(1).astype(int).tolist()
                    ),
                }
            )
    paired = []
    for arm, base in itertools.permutations(records, 2):
        if arm in ("pair", "resample"):
            continue
        for k in SCORES:
            d = grouped[arm][k] - grouped[base][k]
            means = d.mean(1)
            valid = means[1:][np.isfinite(means[1:])]
            ci = interval(valid) if k != "K" and valid.size else ("", "")
            better = d[0] > 0 if k in POSITIVE else d[0] < 0
            paired.append(
                {
                    "arm": arm,
                    "reference": base,
                    "metric": k,
                    "delta": means[0],
                    "lo": ci[0],
                    "hi": ci[1],
                    "better_seeds": int(better.sum()),
                }
            )
    save_rows(root / "scores.csv", result)
    save_rows(root / "paired.csv", paired)
    save_rows(root / "seeds.csv", detail)
    atomic_json_save(checks, root / "coverage.json")
    print(result)
