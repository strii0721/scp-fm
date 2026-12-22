"""EXP_011 offline reconstruction summaries with the EXP_002 weighting rule."""

from collections import defaultdict

import numpy as np

from src.cli.eval_pop_fm import write_csv
from src.evaluation.pop_reference import threshold
from src.evaluation.replay_inputs import unit

SCHEMES = "ABCD"


def _validate_jobs(cfg, jobs):
    """Require the same condition roster for every seed, with no duplicated files."""
    seeds, cases = set(cfg["seeds"]), set(cfg["cases"])
    if (
        not seeds
        or not cases
        or len(seeds) != len(cfg["seeds"])
        or len(cases) != len(cfg["cases"])
    ):
        raise ValueError("Expected distinct folds and seeds")
    if sorted(cfg["sources"]) != ["exp_002", "exp_006", "exp_009", "exp_010"]:
        raise ValueError("Expected all four source experiments exactly once")
    spec = cfg.get("preprocess", {})
    lines = {line["name"] for line in spec.get("datasets", [])}
    samples, conditions, observed = {}, {}, defaultdict(set)
    for job in jobs:
        case, seed = job["case"], job["seed"]
        key, label = job["sample_key"], (job["line"], job["condition"])
        if (
            case not in cases
            or seed not in seeds
            or (lines and label[0] not in lines)
            or label[1] == spec.get("control_label")
        ):
            raise ValueError(f"Unexpected job {job}")
        if (
            samples.setdefault((case, key), label) != label
            or conditions.setdefault(label, (case, key)) != (case, key)
            or seed in observed[label]
        ):
            raise ValueError(f"Duplicate or inconsistent job {job}")
        observed[label].add(seed)
    if {case for case, _ in samples} != cases or any(
        v != seeds for v in observed.values()
    ):
        raise ValueError("Missing folds or seeds")
    if "expected_folds" in spec and "datasets" in spec:
        for case, counts in zip(cfg["cases"], spec["expected_folds"], strict=True):
            for line, n in zip(spec["datasets"], counts, strict=True):
                actual = sum(
                    c == case and name == line["name"]
                    for (name, _), (c, _) in conditions.items()
                )
                if actual != n:
                    raise ValueError(
                        f"Unexpected condition count in {case} for {line['name']}"
                    )


def _read(path, file, name, shape):
    a = file[name]
    if (
        a.shape != shape
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
        or (a < 0).any()
    ):
        raise ValueError(f"Invalid {name} distances in {path}")
    return a


def _load(path, n, reps, refs):
    # The model file already uses ABCD. Reference files split AC and BD.
    real = np.empty((refs, len(SCHEMES), 2), dtype=np.float64)
    for offset, filename in enumerate(("replay.npz", "ot.npz")):
        with np.load(path / filename, allow_pickle=False) as data:
            pairs = _read(path / filename, data, "real", (reps, refs, 2, 2))
            real[:, offset::2, :] = pairs.mean(axis=0, dtype=np.float64)
            if filename == "replay.npz":
                model = _read(
                    path / filename, data, "model", (n, reps, len(SCHEMES), 2)
                )
    return model, real


def _rows(sources, values, **labels):
    for i, scheme in enumerate(SCHEMES):
        for source, (x, y) in zip(sources, values[:, i], strict=True):
            yield dict(
                scheme=scheme, source=source, **labels, input=float(x), holdout=float(y)
            )


def _decisions(sources, model, real, quantile):
    result, reference = [], []
    for i, scheme in enumerate(SCHEMES):
        for j, (x, y) in enumerate(real[:, i], 1):
            reference.append(
                {
                    "scheme": scheme,
                    "replicate": j,
                    "input": x,
                    "holdout": y,
                    "t_real": max(x, y),
                }
            )
        stats = [threshold(pair, real[:, i], quantile) for pair in model[:, i]]
        base = stats[sources.index("exp_002")]
        for source, stat in zip(sources, stats, strict=True):
            rank = 1 + sum(other["t_model"] < stat["t_model"] for other in stats)
            stat["reference_rank"] = stat.pop("rank")
            stat["model_rank"] = rank
            for field in ("input", "holdout", "t_model"):
                stat["delta_" + field] = stat[field] - base[field]
            result.append(dict(scheme=scheme, source=source, **stat))
    return result, reference


def summarize(cfg, jobs, root, dest):
    """Average rounds, seeds, conditions and lines before maximizing the two distances."""
    _validate_jobs(cfg, jobs)
    sources, ev = cfg["sources"], cfg["evaluation"]
    reps, ref = ev["repeats"], ev["reference"]
    if min(reps, ref["repeats"]) < 1:
        raise ValueError("Invalid round or reference count")
    draws, conditions, lines = [], [], []
    by_condition, by_line = defaultdict(list), defaultdict(list)
    for job in sorted(jobs, key=lambda j: (j["case"], j["seed"], j["sample_key"])):
        case, key, seed = job["case"], job["sample_key"], job["seed"]
        line, label = job["line"], job["condition"]
        path = unit(root, job)
        model, real = _load(path, len(sources), reps, ref["repeats"])
        for r in range(reps):
            draws.extend(
                _rows(
                    sources,
                    model[:, r],
                    case=case,
                    seed=seed,
                    line=line,
                    condition=label,
                    sample_key=key,
                    repeat=r,
                )
            )
        by_condition[line, label, case].append(
            (model.mean(axis=1, dtype=np.float64), real)
        )

    # Each element pairs the model array [source, scheme, side] with a reference
    # array [replicate, scheme, side]. The replicate axis survives all reductions.
    def average(group):
        return tuple(np.mean(a, axis=0) for a in zip(*group, strict=True))

    for (line, label, case), group in sorted(by_condition.items()):
        pair = average(group)
        by_line[line].append(pair)
        conditions.extend(
            _rows(sources, pair[0], line=line, condition=label, case=case)
        )
    line_pairs = []
    for line, group in sorted(by_line.items()):
        pair = average(group)
        line_pairs.append(pair)
        lines.extend(_rows(sources, pair[0], line=line))

    model, real = average(line_pairs)
    overall, reference = _decisions(sources, model, real, ref["quantile"])
    dest.mkdir(exist_ok=True, parents=True)
    for name, rows in (
        ("draws", draws),
        ("conditions", conditions),
        ("cell_lines", lines),
        ("reference", reference),
        ("overall", overall),
    ):
        write_csv(dest / f"{name}.csv", rows)
    return overall
