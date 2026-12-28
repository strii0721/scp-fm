"""Use paired queries for the new models and the archived Gaussian encoder."""

from pathlib import Path

import numpy as np

from src.review.epsilon.shared import read, rows, save, sha, tag

from .archive import ARCHIVED_METHOD, checked_source, verify_previous_scores
from .distances import save_arrays
from .metrics import (
    KEYS,
    aggregate,
    bootstrap,
    checks,
    line_scores,
    stress,
    stress_terms,
)


def as_dict(values):
    return dict(zip(KEYS, values.tolist(), strict=True))


def load_file(path, stamp):
    if sha(path) != stamp["files"][path.name]:
        raise ValueError(f"Changed distance file {path}")
    with np.load(path, allow_pickle=False) as p:
        return dict(p)


def read_model(root, method, seed, signature, files, refs):
    dest = root / "runs" / method / f"seed_{seed}"
    stamp = read(dest / "trained.json")
    if stamp["run_id"] != tag([signature, method, seed]) or stamp["sha256"] != sha(
        dest / "best.pt"
    ):
        raise ValueError(f"Invalid fitted model identity in {dest}")
    distances = dest / "distances"
    done = read(distances / "done.json")
    if done["score_id"] != tag(
        [stamp["run_id"], stamp["sha256"], sha(Path(__file__).with_name("score.py"))]
    ):
        raise ValueError(f"Inconsistent scores {dest}")
    results = [load_file(distances / name, done) for name in files]
    for r, m in zip(refs, results, strict=True):
        if any(
            not np.array_equal(r[k], m[k]) for k in ("draws", "names", "valid_names")
        ):
            raise ValueError("Reference and score plans differ")
    return stamp, results


def bulk(ref):
    # Both sides have a common mean across all simulated levels.
    # A constant distance per query represents these exact ties.
    return {
        "retrieval": np.zeros_like(ref["statistics"]),
        "ordering": np.zeros_like(ref["sim_w2"]),
        "validation": ref["bulk_valid"],
        "real": ref["bulk_real"],
    }


def average_stress(records):
    return (
        float(np.mean([s["stress"] for s in records]))
        if all(s["stress"] is not None for s in records)
        else None
    )


def summarize(cfg, root, signature, revision):
    folder = root / "reference"
    ref_stamp = read(folder / "done.json")
    reference_id = tag(
        [
            signature,
            sha(Path(__file__).with_name("reference.py")),
            sha(Path(__file__).with_name("distances.py")),
        ]
    )
    if ref_stamp["signature"] != signature or ref_stamp["reference_id"] != reference_id:
        raise ValueError(
            "W2 reference does not match the prepared data or reference implementation"
        )
    pp = cfg["preprocess"]
    dirs = [v["name"] for v in pp["datasets"]]
    files = [n + ".npz" for n in dirs]
    refs = [load_file(folder / n, ref_stamp) for n in files]
    expected = np.array([pp["expected_conditions"][n][-1] for n in dirs])
    if any(len(r["names"]) != k for k, r in zip(expected, refs, strict=True)):
        raise ValueError("Missing test conditions")
    names = np.concatenate([r["names"] for r in refs])
    line = np.repeat(dirs, expected)
    if len(set(names)) != pp["expected_targets"]["test"]:
        raise ValueError("Wrong target panel")
    control = np.concatenate([np.nanmean(checks(r), axis=0) for r in refs])
    diagnostics = dict(
        zip(
            ("R_v", "R_c", "R_4", "repeat_w2_order"),
            aggregate(control, line).tolist(),
            strict=True,
        )
    )
    methods = list(cfg["study"]["models"])
    include_archive = "comparison" in cfg["study"]
    if include_archive:
        old, source, published = checked_source(cfg, root)
        if ref_stamp["files"] != source["files"]:
            raise ValueError("Reference does not match EXP_082")
        methods.append(ARCHIVED_METHOD)
    methods.append("pseudobulk")
    if methods[0] != "full":
        raise ValueError("The full encoder must index the prespecified contrasts")
    dest = root / "summary"
    dest.mkdir(exist_ok=True)
    training, by_seed, conditions = [], [], []
    results, extra = [], {}
    common_plan = None
    common_ties = None
    for method in methods:
        seeds = cfg["study"]["seeds"] if method != "pseudobulk" else [None]
        per_condition, per_round, stresses = [], [], []
        for seed in seeds:
            if method == "pseudobulk":
                model = list(map(bulk, refs))
            else:
                if method == ARCHIVED_METHOD:
                    tr, model = read_model(
                        old, "full", seed, published["signature"], files, refs
                    )
                else:
                    tr, model = read_model(root, method, seed, signature, files, refs)
                    training.append(tr)
                common_plan = common_plan or tr["validation_plan"]
                if tr["validation_plan"] != common_plan:
                    raise ValueError("Different validation draws")
            local = []
            tied = {}
            terms = []
            for i, (ref, real) in enumerate(zip(refs, model, strict=True)):
                values, ties = line_scores(ref, real)
                local.append(values)
                tied[dirs[i]] = ties
                terms.append(stress_terms(ref, real))
            common_ties = common_ties or tied
            if tied != common_ties:
                raise ValueError("Inconsistent handling of tied W2")
            stress_i = stress(terms)
            stresses.append(stress_i)
            scores = np.concatenate(local, axis=1)
            per_round.append(scores)
            reduced = np.nanmean(scores, axis=0)
            per_condition.append(reduced)
            by_seed.append(
                dict(
                    method=method,
                    seed=seed,
                    **as_dict(aggregate(reduced, line)),
                    scale=stress_i["scale"],
                    stress=stress_i["stress"],
                    issue=stress_i.get("issue"),
                )
            )
        means = np.mean(per_condition, axis=0)
        for i, target in enumerate(names):
            conditions.append(
                dict(method=method, line=line[i], target=target, **as_dict(means[i]))
            )
        results.append(means)
        extra[method] = average_stress(stresses)
        save_arrays(
            dest / f"{method}_scores.npz",
            scores=np.stack(per_round),
            targets=names,
            lines=line,
            metrics=np.asarray(KEYS),
        )
    panel = np.stack(results, axis=1)
    inference = cfg["study"]["bootstrap"]
    average, point, lower, threshold, rank = bootstrap(panel, line, names, inference)
    descriptive = {
        name: as_dict(average[i]) | {"Stress": extra[name]}
        for i, name in enumerate(methods)
    }
    if include_archive:
        verify_previous_scores(old, published, dest, descriptive)
    comparisons = []
    for i, method in enumerate(methods[:-1]):
        for j, metric in enumerate(KEYS):
            comparisons.append(
                {
                    "comparison": "full_vs_chance"
                    if i == 0
                    else f"full_minus_{method}",
                    "metric": metric,
                    "estimate": float(point[i, j]),
                    "lower": float(lower[i, j]),
                    "threshold": float(threshold[i, j]),
                    "supported": bool(lower[i, j] > threshold[i, j]),
                }
            )
    rows(
        dest / "results.csv", [dict(method=m, **rec) for m, rec in descriptive.items()]
    )
    rows(dest / "comparisons.csv", comparisons)
    rows(dest / "seeds.csv", by_seed)
    rows(dest / "training.csv", training)
    rows(dest / "conditions.csv", conditions)
    rows(
        dest / "cell_lines.csv",
        [
            dict(line=name, method=method, **as_dict(panel[line == name, i].mean(0)))
            for name in dirs
            for i, method in enumerate(methods)
        ],
    )
    rows(
        dest / "diagnostics.csv",
        [
            {
                "line": line[i],
                "target": target,
                "var": control[i, 0],
                "cov": control[i, 1],
                "fourth": control[i, 2],
                "repeat_order": control[i, 3],
            }
            for i, target in enumerate(names)
        ],
    )
    save(
        dest / "results.json",
        {
            "signature": signature,
            "revision": revision,
            "validation_plan": common_plan,
            "reference_id": ref_stamp["reference_id"],
            "results": descriptive,
            "comparisons": comparisons,
            "checks": diagnostics,
            "ties": common_ties,
            "bootstrap": dict(**inference, lower_rank=rank),
            "targets": len(set(names)),
            "conditions": len(names),
            "trained": len(training),
            "archived": (
                {
                    "name": ARCHIVED_METHOD,
                    "signature": published["signature"],
                    "models": len(cfg["study"]["seeds"]),
                }
                if include_archive
                else None
            ),
        },
    )
    print("Results", descriptive, "Diagnostic controls", diagnostics, flush=True)
