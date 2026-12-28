"""Recount EXP_083 directly from archived distances without an encoder or a dataset.

This check uses no project metric functions. It verifies matched draws, individual
query scores, validation selection, resampling by target, and scaled distances.
"""

import argparse
import csv
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

KEYS = ("R_v", "R_c", "R_4", "R_real", "C_v", "C_c", "C_4", "C_real")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-12)


def read(path):
    return json.loads(path.read_text())


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(folder, line):
    path = folder / (line + ".npz")
    check(
        digest(path) == read(folder / "done.json")["files"][path.name],
        f"Changed {path}",
    )
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def retrieve(d):
    credit = []
    for matrix in (d, d.swapaxes(-2, -1)):
        target = np.diagonal(matrix, axis1=-2, axis2=-1)[..., None]
        credit.append((~(matrix < target).any(-1)) / (matrix == target).sum(-1))
    return np.mean(credit, axis=0)


def order(d, m, simulated=False, repeat=False):
    n = d.shape[-1]
    triples = np.array(
        [
            [(q, i, j) for i, j in combinations(range(n), 2) if q not in (i, j)]
            for q in range(n)
        ]
    )
    q, i, j = np.moveaxis(triples, -1, 0)
    votes = []
    for x, y in [(d, m), (d.swapaxes(-1, -2), m.swapaxes(-1, -2))]:
        dx = x[..., q, i] - x[..., q, j]
        dy = y[..., q, i] - y[..., q, j]
        ignored = (dx == 0) | (repeat & (dy == 0))
        vote = ((dx > 0) == (dy > 0)).astype(float)
        vote[dy == 0] = 0.5
        vote[ignored] = np.nan
        votes.append(vote)
        if repeat:
            break
    return np.nanmean(
        np.concatenate(votes, axis=-1), axis=(-1, -2) if simulated else -1
    )


def rescale(refs, models):
    # Solve a one-parameter least squares problem on validation pairs. The
    # square-root weights give every line the same total weight.
    def stack(validation):
        blocks = []
        for ref, mod in zip(refs, models, strict=True):
            if validation:
                a, b = ref["valid_w2"], mod["validation"]
                mask = np.triu(np.ones(a.shape[1:], bool), 1)
            else:
                a, b = ref["real_w2"], mod["real"]
                mask = ~np.eye(a.shape[-1], dtype=bool)
            pairs = np.stack((a[:, mask].ravel(), b[:, mask].ravel()))
            blocks.append(pairs / math.sqrt(pairs.shape[1]))
        return np.hstack(blocks)

    d, p = stack(True)
    if not np.any(p):
        return None, None
    scale = np.linalg.lstsq(p[:, None], d, rcond=None)[0].item()
    x, y = stack(False)
    if not np.any(x):
        return None, None
    return scale, np.linalg.norm(x - scale * y) / np.linalg.norm(x)


def confirm_inference(report, records, panel, names, lines, methods):
    # Bootstrap already paired *differences* and construct one normalized
    # query-weight matrix. Each column represents one condition, not a draw.
    groups, idx = np.unique(names, return_inverse=True)
    idx = idx.ravel()
    levels = np.unique(lines)
    chance = (
        [1 / 3] * 3 + [np.mean([1 / np.sum(lines == li) for li in levels])] + [0.5] * 4
    )
    spec = report["bootstrap"]
    rng = np.random.default_rng(spec["seed"])
    comparisons = np.stack([panel[0]] + [panel[0] - a for a in panel[1:-1]], axis=1)
    x = comparisons.reshape(len(names), -1)
    check(
        len(records) == x.shape[-1] == (len(methods) - 1) * len(KEYS),
        "Incomplete comparison family",
    )
    q = math.ceil(spec["resamples"] * spec["family_alpha"] / len(records))
    check(q == spec["lower_rank"], "Wrong lower rank")
    draws = []
    for start in range(0, spec["resamples"], spec["chunk"]):
        n = min(spec["resamples"] - start, spec["chunk"])
        weights = rng.multinomial(
            len(groups), np.ones(len(groups)) / len(groups), size=n
        )[:, idx].astype(float)
        for li in levels:
            w = lines == li
            weights[:, w] /= weights[:, w].sum(1, keepdims=True) * len(levels)
        draws.append(weights @ x)
    lower = np.sort(np.vstack(draws), axis=0)[q - 1]
    means = np.mean([x[lines == li].mean(0) for li in levels], axis=0)
    for i, rec in enumerate(records):
        threshold = chance[i] if i < len(KEYS) else 0.0
        row = i // len(KEYS)
        expected = "full_vs_chance" if row == 0 else f"full_minus_{methods[row]}"
        check(
            rec["comparison"] == expected and rec["metric"] == KEYS[i % len(KEYS)],
            "Wrong comparison order",
        )
        close(
            [float(rec[k]) for k in ("lower", "estimate", "threshold")],
            [lower[i], means[i], threshold],
        )
        check(
            rec["supported"] == str(bool(lower[i] > threshold)),
            "Wrong comparison decision",
        )
    return q


def check_weight_diagnostic(root, cfg, report, lines, refs):
    """Verify aggregation and align each diagnostic with the corresponding fit and cells."""
    d = root / "weights"
    diagnostics = read(d / "results.json")
    check(report["signature"] == diagnostics["signature"], "Wrong weight study")
    files = diagnostics["files"]
    check(
        digest(d / "by_line.csv") == files["by_line.csv"], "Changed diagnostic summary"
    )
    rows = table(d / "by_line.csv")
    groups = ["full", "gaussian", "gaussian_082"]
    seeds = cfg["study"]["seeds"]
    expected = len(groups) * len(lines) * len(seeds)
    check(len(rows) == expected == len(files) - 1, "Incomplete weight diagnostics")
    keyed = {(r["method"], int(r["seed"]), r["line"]): r for r in rows}
    summary = {}
    for method in groups:
        averages = []
        for seed in seeds:
            loc = root / "runs" / method
            if method == "gaussian_082":
                loc = (
                    root.parent / cfg["study"]["comparison"]["experiment"] / "runs/full"
                )
            stamp = read(loc / f"seed_{seed}" / "trained.json")
            means = []
            for line, ref in zip(lines, refs, strict=True):
                row = keyed[method, seed, line]
                check(
                    stamp["sha256"] == row["checkpoint"], "Wrong diagnostic checkpoint"
                )
                filename = f"{method}_{seed}_{line}.npz"
                check(
                    digest(d / filename) == files[filename], "Changed weight diagnostic"
                )
                with np.load(d / filename, allow_pickle=False) as data:
                    for k in ("names", "draws"):
                        np.testing.assert_array_equal(data[k], ref[k])
                    sd = data["relative_sd"]
                    ratios = data["ratio_max"]
                    check(
                        sd.shape
                        == ratios.shape
                        == (cfg["study"]["rounds"], len(ref["names"]), 2),
                        "Wrong population count",
                    )
                    check(
                        np.isfinite(sd).all()
                        and (sd >= 0).all()
                        and np.isfinite(ratios).all()
                        and (ratios >= 1).all(),
                        "Invalid weight statistic",
                    )
                    close(float(row["relative_sd"]), sd.mean())
                    close(float(row["observed_max_ratio"]), ratios.max())
                    if method != "full":
                        check(
                            float(row["bound"]) + 1e-5 >= ratios.max(),
                            "Gaussian bound violation",
                        )
                    means.append(sd.mean())
            averages.append(float(np.mean(means)))
        supplied = diagnostics["summary"][method]
        close(averages, supplied["seeds"])
        close(np.mean(averages), supplied["relative_sd"])
        summary[method] = float(np.mean(averages))
    return summary


def verify(root, cfg, *, weights=True):
    out = root / "summary"
    report = read(out / "results.json")
    methods = list(cfg["study"]["models"])
    if "comparison" in cfg["study"]:
        spec = cfg["study"]["comparison"]
        archived = root.parent / spec["experiment"]
        check(
            digest(archived / "summary/results.json") == spec["results_sha256"],
            "Changed EXP_082 results",
        )
        check(
            digest(archived / "summary/full_scores.npz") == spec["scores_sha256"],
            "Changed archived scores",
        )
        check(
            digest(archived / "reference/done.json") == spec["reference_sha256"],
            "Changed reference",
        )
        check(
            read(archived / "reference/done.json")["files"]
            == read(root / "reference/done.json")["files"],
            "Different reference data",
        )
        methods.append("gaussian_082")
    methods.append("pseudobulk")
    lines = [d["name"] for d in cfg["preprocess"]["datasets"]]
    refs = [load(root / "reference", li) for li in lines]
    names = np.concatenate([r["names"] for r in refs])
    line_ids = np.repeat(lines, [len(r["names"]) for r in refs])
    check(
        len(names) == report["conditions"] and len(set(names)) == report["targets"],
        "Wrong test panel size",
    )
    check(
        len(set(names)) == cfg["preprocess"]["expected_targets"]["test"],
        "Unexpected number of test targets",
    )
    check(
        not set(names).intersection(np.concatenate([r["valid_names"] for r in refs])),
        "Shared validation and test target",
    )
    check(
        all(report["bootstrap"][k] == v for k, v in cfg["study"]["bootstrap"].items()),
        "Changed bootstrap settings",
    )
    counts = {"validation": 0, "test": 0}
    control = []
    for r in refs:
        d = r["real_w2"]
        n = len(r["names"])
        v = len(r["valid_names"])
        check(
            len(d) == cfg["study"]["rounds"] and len(set(r["names"])) == n,
            "Missing conditions",
        )
        check(not set(r["names"]) & set(r["valid_names"]), "Test/validation overlap")
        counts["validation"] += len(d) * math.comb(v, 2)
        counts["test"] += len(d) * n * (n - 1)
        control.append(
            np.r_[
                retrieve(r["statistics"]).mean(axis=(0, 1, 3)),
                order(d, d.transpose(0, 2, 1), repeat=True).mean(),
            ]
        )
    close(
        [report["checks"][k] for k in ("R_v", "R_c", "R_4", "repeat_w2_order")],
        np.mean(control, axis=0),
    )
    csv = table(out / "results.csv")
    seed_csv = table(out / "seeds.csv")
    panel = []
    fitted = 0
    check([r["method"] for r in csv] == methods, "Unexpected result rows")
    for j, method in enumerate(methods):
        seeds = cfg["study"]["seeds"] if method != "pseudobulk" else [None]
        stresses = []
        all_scores = []
        for seed in seeds:
            if seed is None:
                models = [
                    {
                        "real": r["bulk_real"],
                        "validation": r["bulk_valid"],
                        "retrieval": np.zeros_like(r["statistics"]),
                        "ordering": np.zeros_like(r["sim_w2"]),
                    }
                    for r in refs
                ]
            else:
                if method == "gaussian_082":
                    run = archived / "runs/full" / f"seed_{seed}"
                else:
                    run = root / "runs" / method / f"seed_{seed}"
                stamp = read(run / "trained.json")
                hist = read(run / "history.json")
                best = min(hist, key=lambda e: e["validation"])
                check(
                    len(hist) == stamp["epochs"]
                    and best["epoch"] == stamp["best_epoch"]
                    and hist[-1]["stop_reason"] in ("early_stopping", "max_epochs"),
                    "Wrong checkpoint",
                )
                close(best["validation"], stamp["best_loss"])
                check(
                    stamp["validation_plan"] == report["validation_plan"],
                    "Different validation draws",
                )
                if weights:
                    check(stamp["sha256"] == digest(run / "best.pt"), "Changed weights")
                models = [load(run / "distances", li) for li in lines]
                for r, m in zip(refs, models, strict=True):
                    for key in ("names", "valid_names", "draws"):
                        np.testing.assert_array_equal(r[key], m[key])
                fitted += int(method != "gaussian_082")
            local = []
            for r, m in zip(refs, models, strict=True):
                local.append(
                    np.concatenate(
                        [
                            retrieve(m["retrieval"]).mean(-1),
                            retrieve(m["real"])[..., None],
                            order(r["sim_w2"], m["ordering"], True),
                            order(r["real_w2"], m["real"])[..., None],
                        ],
                        axis=-1,
                    )
                )
            all_scores.append(np.concatenate(local, axis=1))
            a, s = rescale(refs, models)
            row = seed_csv.pop(0)
            check(
                row["method"] == method
                and row["seed"] == ("" if seed is None else str(seed)),
                "Missing seed",
            )
            per_line = [np.nanmean(a, axis=0).mean(0) for a in local]
            close([float(row[k]) for k in KEYS], np.mean(per_line, axis=0))
            if s is not None:
                close([float(row["scale"]), float(row["stress"])], [a, s])
            else:
                check(not row["stress"], "Undefined stress")
            stresses.append(s)
        with np.load(out / (method + "_scores.npz"), allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw["lines"], line_ids)
            np.testing.assert_array_equal(raw["targets"], names)
            np.testing.assert_array_equal(raw["metrics"], KEYS)
            close(np.stack(all_scores), raw["scores"])
        if method == "gaussian_082":
            with np.load(
                archived / "summary/full_scores.npz", allow_pickle=False
            ) as saved:
                close(np.stack(all_scores), saved["scores"])
        cond = np.nanmean(all_scores, axis=1).mean(0)
        panel.append(cond)
        rates = np.mean([cond[line_ids == li].mean(0) for li in lines], axis=0)
        for data in (csv[j], report["results"][method]):
            close([float(data[k]) for k in KEYS], rates)
            if None not in stresses:
                close(float(data["Stress"]), np.mean(stresses))
            else:
                check(data["Stress"] in (None, ""), "Invalid stress average")
    check(not seed_csv and fitted == report["trained"], "Inconsistent model count")
    records = table(out / "comparisons.csv")
    rank = confirm_inference(report, records, panel, names, line_ids, methods)
    for rec, backup in zip(records, report["comparisons"], strict=True):
        check(
            all(str(v) == rec[k] for k, v in backup.items()),
            "JSON and CSV comparisons differ",
        )
    return {
        "relative_weight_sd": check_weight_diagnostic(root, cfg, report, lines, refs),
        "models": fitted,
        "archive_models": len(cfg["study"]["seeds"])
        if "gaussian_082" in methods
        else 0,
        "weights_checked": weights,
        "conditions": len(names),
        "targets": len(set(names)),
        "stress_pairs": counts,
        "comparisons": len(records),
        "lower_rank": rank,
        "results_sha256": digest(out / "results.json"),
        "comparisons_sha256": digest(out / "comparisons.csv"),
    }


def variance_order(root, cfg):
    """Post hoc breakdown of C_v. This never supplies a decision threshold."""
    levels = cfg["study"]["ordering"]["levels"]
    check(
        np.all(np.diff(levels) > 0) and min(levels) > 0,
        "Need ascending variance levels",
    )
    n = len(levels)

    def differences(x):
        # Every row is a query. Subtract a higher-variance candidate distance
        # from a lower-variance one, excluding candidates at the query level.
        return np.stack(
            [
                np.stack(
                    [
                        direction[..., q, i] - direction[..., q, j]
                        for direction in (x, x.swapaxes(-1, -2))
                        for i, j in combinations(range(n), 2)
                        if q not in (i, j)
                    ],
                    axis=-1,
                )
                for q in range(n)
            ]
        )

    support = np.zeros(n, dtype=np.int64)
    smaller = np.zeros_like(support)
    tied = np.zeros_like(support)
    lines = []
    for record in cfg["preprocess"]["datasets"]:
        line = record["name"]
        d = differences(load(root / "reference", line)["sim_w2"][:, :, 0])
        support += (d != 0).sum((1, 2, 3))
        smaller += (d < 0).sum((1, 2, 3))
        tied += (d == 0).sum((1, 2, 3))
        scores = []
        for seed in cfg["study"]["seeds"]:
            model = load(root / "runs" / "full" / f"seed_{seed}" / "distances", line)
            m = differences(model["ordering"][:, :, 0])
            credit = np.where(
                d == 0, np.nan, np.where(m == 0, 0.5, (d * m > 0).astype(float))
            )
            scores.append(np.nanmean(credit, axis=(1, 2, 3)))
        lines.append(np.mean(scores, axis=0))
    return {
        "analysis": "post hoc breakdown of C_v by query",
        "query_scale": levels,
        "valid_pairs": support.tolist(),
        "tied_W2_pairs": tied.tolist(),
        "W2_prefers_lower_variance": smaller.tolist(),
        "full_agreement_by_query": np.mean(lines, axis=0).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="Path to outputs/exp_083")
    p.add_argument(
        "--scores-only",
        action="store_true",
        help="Allow model weights to have been removed",
    )
    p.add_argument(
        "--variance-order",
        action="store_true",
        help="Describe the C_v comparisons by query level separately from formal verification",
    )
    args = p.parse_args()
    cfg = yaml.safe_load((args.output / "config.yaml").read_text())
    if args.variance_order:
        result = variance_order(args.output, cfg)
    else:
        result = verify(args.output, cfg, weights=not args.scores_only)
    print(json.dumps(result, indent=2))
