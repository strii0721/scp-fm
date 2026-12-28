"""Independent SCP-FM EXP_001 audit from Norman H5AD and saved predictions.

Run on the node with the original PCA cache. This deliberately imports no
training, evaluation, preprocessing or aggregation code from the project.
"""

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits


def read(path):
    return json.loads(path.read_text())


def column(node):
    if isinstance(node, h5py.Dataset):
        return node.asstr()[:]
    return node["categories"].asstr()[:][node["codes"][:]]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source(archive):
    with h5py.File(archive) as f:
        x = f["X"]
        matrix = csr_matrix(
            (x["data"][:], x["indices"][:], x["indptr"][:]), shape=x.attrs["shape"]
        )
        labels = column(f["obs/condition"])
        symbols = column(f["var/gene_name"]).tolist()
        roles = {i: column(f[f"obs/split{i}"]) for i in range(1, 6)}
    controls = np.sort(
        np.random.RandomState(2024).permutation(np.flatnonzero(labels == "ctrl"))[:500]
    )
    return matrix, labels, roles, controls, symbols


def target_coverage(raw, labels, held, symbols):
    # The gene descriptors depend on variation in training controls only.
    controls = np.setdiff1d(np.flatnonzero(labels == "ctrl"), held)
    targets = sorted({g for name in set(labels) for g in name.split("+")} - {"ctrl"})
    expression = raw[controls][:, [symbols.index(g) for g in targets]].toarray()
    unavailable = {
        gene
        for gene, span in zip(targets, np.ptp(expression, axis=0), strict=True)
        if span == 0
    }
    return len(targets), unavailable


def expected_group(condition, seen):
    genes = set(condition.split("+")) - {"ctrl"}
    return "S" if len(genes) == 1 else f"D{len(genes & seen)}"


def independent_metrics(target, estimate, axes):
    delta = estimate - target
    r2 = 1 - np.sum(delta**2, axis=-1) / np.sum((target - target.mean()) ** 2)
    energy = 2 * np.sum((delta @ axes) ** 2, axis=-1)
    return np.stack([r2, energy], -1)


def pairwise(a, b):
    def avg(x, y):
        return cdist(x, y, metric="sqeuclidean").mean()

    return 2 * avg(a, b) - avg(a, a) - avg(b, b)


def summary(values):
    result = defaultdict(list)
    for (_, _, group), pairs in values.items():
        for k, metric in enumerate(("r2", "e")):
            result[f"{metric}_{group}"].append(
                statistics.median(row[k] for row in pairs)
            )
    return {k: statistics.fmean(v) for k, v in result.items()}


def verify(project):
    root = project / "outputs/scp_fm/exp_001"
    cfg, plan = read(root / "config.json"), read(root / "plan.json")
    raw, labels, roles, held, symbols = source(project / cfg["runtime"]["archive"])
    require(raw.shape == (89357, 5045), "Unexpected raw dimensions")
    cache = Path(cfg["runtime"]["dataset_root"]) / "norman_biolord"
    target_count, no_variance = target_coverage(raw, labels, held, symbols)
    affected = defaultdict(int)
    ctrl = raw[held].toarray()
    ctrl_digest = hashlib.sha256(ctrl.tobytes()).hexdigest()
    ctrl_mean = ctrl.mean(0, dtype="f8")
    saved = {}
    with (root / "summary/condition_scores.csv").open() as fp:
        for row in csv.DictReader(fp):
            key = (
                int(row["split"]),
                int(row["seed"]),
                int(row["round"]),
                row["condition"],
            )
            require(key not in saved, "Duplicate test row")
            saved[key] = row
    values, base = defaultdict(list), defaultdict(list)
    # Descriptive check only. The primary results always include every row.
    varying, varying_base = defaultdict(list), defaultdict(list)
    errors = np.zeros(2)
    explicit = 0
    pairwise_error = 0.0
    entries = 0
    for split, role in roles.items():
        axes = np.load(cache / f"pca_{split}.npy").astype("f8")
        folder = root / f"split_{split}"
        stats = plan[str(split)]
        training = set(labels[role == "train"]) - {"ctrl"}
        seen = {
            g
            for name in training
            if "ctrl" in name.split("+")
            for g in name.split("+")
            if g != "ctrl"
        }
        validation = set(labels[role == "test"])
        names = sorted(set(labels[role == "ood"]))
        require(
            len(names) == stats["test_conditions"]
            and len(validation) == stats["validation_conditions"],
            "Condition count mismatch",
        )
        require(
            int((role == "train").sum()) - len(ctrl) == stats["fit_cells"],
            "Training size mismatch",
        )
        require(int((role == "ood").sum()) == stats["test_cells"], "Test size mismatch")
        targets = {}
        for name in names:
            ids = np.flatnonzero((role == "ood") & (labels == name))
            group = expected_group(name, seen)
            if no_variance.intersection(name.split("+")):
                affected[group] += 1
            target = raw[ids].toarray().mean(0, dtype="f8")
            targets[name] = (ids, group, target)
            identity = independent_metrics(target, ctrl_mean, axes)
            base[0, 0, group].append(identity)
            if no_variance.isdisjoint(name.split("+")):
                varying_base[0, 0, group].append(identity)
        for seed in [17, 43, 89]:
            where = folder / f"seed_{seed}"
            model = read(where / "generated.json")
            require(
                model["conditions"] == names and model["control_sha"] == ctrl_digest,
                "Incorrect inference inputs",
            )
            fit = read(where / "coverage_best.json")
            require(
                fit["cells"] == stats["fit_cells"] and fit["controls"] == 6853,
                "Incomplete training cells",
            )
            require(
                set(fit["conditions"]) == training
                and min(fit["conditions"].values()) > 0,
                "Incomplete training conditions",
            )
            valid = read(where / "validation.json")
            require(
                all(x["conditions"] == len(validation) for x in valid),
                "Incomplete validation",
            )
            require(
                max(valid, key=lambda x: x["median_r2"])["step"]
                == read(where / "trained.json")["best_step"],
                "Checkpoint selection mismatch",
            )
            codes = np.load(where / "predictions.npy", mmap_mode="r")
            with np.load(where / "epsilon.npz") as codec:
                centers = codec["centers"]
            tested = set()
            for j, name in enumerate(names):
                ids, group, target = targets[name]
                block = centers[codes[j]].reshape(500, -1)[:, :5045].astype("f8")
                picks = [
                    np.random.default_rng([12121, 1, split, seed, r, j]).integers(
                        500, size=500
                    )
                    for r in range(10)
                ]
                weights = np.stack([np.bincount(idx, minlength=500) for idx in picks])
                metrics = independent_metrics(target, weights @ block / 500, axes)
                if group not in tested:
                    direct = pairwise(
                        block[picks[0]] @ axes, raw[ids].astype("f8") @ axes
                    )
                    pairwise_error = max(pairwise_error, abs(direct - metrics[0, 1]))
                    explicit += 1
                    tested.add(group)
                for r, score in enumerate(metrics):
                    row = saved.pop((split, seed, r, name))
                    require(
                        row["group"] == group
                        and int(row["reference_cells"]) == len(ids)
                        and int(row["candidate_cells"]) == 500,
                        "Score metadata mismatch",
                    )
                    errors = np.maximum(
                        errors, np.abs(score - [float(row["r2"]), float(row["e"])])
                    )
                    values[seed, r, group].append(score)
                    if no_variance.isdisjoint(name.split("+")):
                        varying[seed, r, group].append(score)
                    entries += 1
            require(len(tested) == 4, "Missing group")
        print(
            "Checked split", split, "through", entries, "condition scores", flush=True
        )
    require(
        not saved and entries == 16830 and explicit == 60, "Missing or extra scores"
    )
    require(errors.max() < 1e-8 and pairwise_error < 1e-8, "Independent metrics differ")
    results = read(root / "summary/results.json")["methods"]
    independent = {"SCP-FM": summary(values), "control": summary(base)}
    for name, scores in independent.items():
        require(
            set(scores) == set(results[name]) and len(scores) == 8, "Missing metrics"
        )
        for metric, score in scores.items():
            require(
                abs(score - results[name][metric]) < 1e-8, f"{name} {metric} differs"
            )
    return {
        "target_genes": target_count,
        "zero_variance_training_control_genes": sorted(no_variance),
        "affected_test_records_by_group": dict(affected),
        "sensitivity_only_varying_targets": {
            "records": sum(len(x) for x in varying_base.values()),
            "SCP-FM": summary(varying),
            "control": summary(varying_base),
        },
        "checked_rows": entries,
        "direct_pairwise_checks": explicit,
        "max_pairwise_error": pairwise_error,
        "max_r2_error": float(errors[0]),
        "max_energy_error": float(errors[1]),
        "independent": independent,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path.cwd())
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        audit = verify(args.project)
    text = json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False)
    (args.project / "outputs/scp_fm/exp_001/summary/verification.json").write_text(text + "\n")
    print(text)
