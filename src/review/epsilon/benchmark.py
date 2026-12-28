"""Run in a fresh Python process with the pinned benchmark on sys.path.

The historical source is a read-only Git archive. Its package is also named
src, so never import the current model in this process.
"""

import importlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from shared import (
    checked_plan,
    guard,
    hash_array,
    mean,
    read,
    sample,
    save,
    sha,
    tag,
)


def from_registered(env, cfg, source, split, stage, stamp, plan, dest):
    from src.cli.preprocess import digest
    from src.data.registered import Population, validation_plan

    folder = stage / f"split_{split}"
    folder.mkdir()
    save(stage / "prepared.json", stamp)
    (folder / "plan.json").symlink_to(source / f"split_{split}" / "plan.json")
    old_cfg = cfg["runtime"]["dataset_root"]
    if digest(cfg) != stamp["config"]:
        raise ValueError("Changed configuration for the historical split")
    v = plan["roles"]["valid"]
    val = validation_plan(
        [np.asarray(v[k], dtype=np.int64) for k in sorted(v)],
        cfg["cells"],
        cfg["train"],
    )
    np.save(folder / "validation.npy", val)
    # Use the archived loader at the original cache path, including its hash checks.
    pop = Population(cfg, stage, split)
    if cfg["runtime"]["dataset_root"] != old_cfg:
        raise ValueError("Unexpected dataset root")
    pop.cfg["runtime"].update(output_root=str(dest.parent), exp_name=dest.name)
    if env["source"] == 28:
        pop.cfg["data"]["directory"] = str(Path(env["data"]) / "PRiMeFlow")
    return (
        pop,
        pop.x,
        pop.genes,
        pop.roles["train"],
        pop.roles["valid"],
        pop.test,
        pop.test,
        cfg["evaluation"]["full_cells"],
        plan["source"]["matrix"],
    )


def from_benchmark(env, cfg, source, split, stage, stamp, plan, dest):
    from src.cli.preprocess import digest

    source_id = env["source"]
    if digest([cfg, stamp["revision"]]) != stamp["signature"]:
        raise ValueError("Original experiment configuration mismatch")
    if source_id == 19:
        from src.cli import exp_019 as base

        pop = base._load(cfg, split)
        count = cfg["cells"]
    else:
        from src.cli import reconstruction as base
        from src.utils.config import load_config

        spec = load_config(f"configs/experiments/exp_{source_id:03}_pool.yaml")
        if spec["benchmark"] != cfg["benchmark"]:
            raise ValueError("Different scoring protocol")
        count = spec["target_cells"]
        extra = []
        if source_id in (27, 29):
            extra.append(importlib.import_module("src.data." + cfg["benchmark"]))
        pop = base._load(cfg, split, *extra)
        cfg["evaluation"]["target_cells"] = count
    rebuilt = base._plan(pop, cfg, stage / f"split_{split}", stamp["signature"])
    if rebuilt != stamp["plans"][str(split)]:
        raise ValueError("Rebuilt indices differ from the registered split")
    x = pop.data.x
    path = Path(x.filename).parent
    manifest = read(path / "manifest.json")
    with np.load(path / "index.npz") as index:
        genes = index["genes"].tolist()
    if "genes" in plan and list(genes) != plan["genes"]:
        raise ValueError("Benchmark gene order differs")
    train = dict(zip(pop.fit, pop.pools["fit"], strict=True))
    valid = dict(zip(pop.valid, pop.pools["valid"], strict=True))
    full = getattr(pop.data, "full_test", None) or pop.data.test
    return (
        pop,
        x,
        genes,
        train,
        valid,
        full,
        pop.data.test,
        count,
        manifest["files"]["x.npy"],
    )


def load_split(env, split, dest):
    from src.cli.preprocess import digest
    from src.utils.config import load_config

    old = env["source"]
    name = f"exp_{old:03}"
    registered = old in (25, 28)
    suffix = "" if registered else "_mk_mmd"
    cfg = load_config(f"configs/experiments/{name}{suffix}.yaml")
    source = Path(env["archive_root"]) / cfg["runtime"]["exp_name"]
    stamp = read(source / "prepared.json")
    plan = read(source / f"split_{split}" / "plan.json")
    identity = digest(plan)
    if (
        identity != stamp["plans"][str(split)]
        or list(map(int, sorted(stamp["plans"]))) != env["splits"]
    ):
        raise ValueError("Unexpected registered split or identifiers")
    ev = cfg["evaluation"]
    if (
        cfg["seeds"] != env["seeds"]
        or ev["rounds"] != env["rounds"]
        or ev["seed"] != env["rng"]
    ):
        raise ValueError("Benchmark seed or repetition count changed")
    with tempfile.TemporaryDirectory() as td:
        loader = from_registered if registered else from_benchmark
        pop, x, genes, train, valid, test, ref, size, matrix_hash = loader(
            env, cfg, source, split, Path(td), stamp, plan, dest
        )
    if size != env["target"] or len(genes) != env["genes"][env["splits"].index(split)]:
        raise ValueError("Unexpected target or number of genes")
    targets = checked_plan(x, genes, train, valid, test, ref, size)
    if env["source"] == 23:
        if not all(k["output"] == min(k["input"], 1000) for k in targets.values()):
            raise ValueError("Incorrect PerturbNet scoring cap")
    elif any(k["input"] != k["reference"] for k in targets.values()):
        raise ValueError("Unexpected truncation")
    names = sorted(train)
    fit = np.concatenate([train[k] for k in names]).astype("i8")
    test_ids = np.concatenate([test[k] for k in targets]).astype("i8")
    provenance = {
        "protocol": env["revision"],
        "plan": identity,
        "seed": env["rng"],
        "matrix": str(Path(x.filename).resolve()),
        "sha256": matrix_hash,
        "genes": genes,
        "train_names": names,
        "train_sizes": [len(train[k]) for k in names],
        "train_rows": hash_array(fit),
        "test_rows": hash_array(test_ids),
        "valid_cells": sum(map(len, valid.values())),
        "targets": targets,
        "reference_rows": hash_array(
            np.concatenate([ref[k] for k in targets]).astype("i8")
        ),
    }
    return pop, cfg, provenance, fit, test_ids


def export(env, split, dest):
    out = dest / f"split_{split}"
    with guard(out / ".plan.lock"):
        _pop, _cfg, plan, fit, test = load_split(env, split, dest)
        old = out / "plan.json"
        if old.exists() and read(old) != plan:
            raise ValueError("Incompatible saved split")
        source = Path(plan["matrix"])
        if sha(source) != plan["sha256"]:
            raise ValueError(f"Matrix does not match original checksum: {source}")
        np.savez(out / "rows.npz", fit=fit, test=test)
        save(old, plan)
        print(
            "Verified",
            env["name"],
            split,
            "train",
            len(fit),
            "test",
            len(test),
            "genes",
            len(plan["genes"]),
            "max input",
            max(t["input"] for t in plan["targets"].values()),
            flush=True,
        )


def draw(plan, support, centers, seed, split, r):
    groups = {}
    pos = 0
    for j, (label, t) in enumerate(plan["targets"].items()):
        end = pos + t["input"]
        codes = sample(
            support[pos:end], t["output"], [plan["seed"], 1, split, seed, r, j]
        )
        groups[label] = np.ascontiguousarray(
            centers[codes].reshape(len(codes), -1)[:, : len(plan["genes"])]
        )
        pos = end
    if len(support) != pos or any(
        a.shape != (plan["targets"][k]["output"], len(plan["genes"]))
        for k, a in groups.items()
    ):
        raise ValueError("Incomplete scored population")
    return groups


def evaluate(env, cfg, pop, groups, path, r):
    old = env["source"]
    if old == 19:
        from src.cli.exp_019 import score

        values = np.stack([groups[k] for k in pop.inputs[r]])
        scores = score(pop, values, path, cfg["evaluation"]["threads"], r)
        return {"scores": scores, "valid_de": read(path / "coverage.json")["valid"]}
    if old in (25, 28):
        module = importlib.import_module("src.evaluation." + cfg["benchmark"])
        return module.evaluate(pop, groups, path, r, "full")
    from src.evaluation import pooled_adapter

    return {"scores": pooled_adapter.evaluate(pop, groups, path, cfg, r)}


def checked_output(folder, expected):
    record = read(folder / "done.json")
    if record["identity"] != expected or not record["files"]:
        raise ValueError(f"Missing provenance: {folder}")
    for name, s in record["files"].items():
        if sha(folder / name) != s:
            raise ValueError(f"Score file changed: {folder / name}")
    return record["scores"]


def work_id(env, plan, training, seed, r):
    return tag(
        [
            env["revision"],
            tag(plan),
            training["identity"],
            training["supports"][str(seed)],
            seed,
            r,
        ]
    )


def restore_projection(env, pop, dest):
    """Recreate deleted scoring artifacts under the original numerical settings."""
    import torch
    from threadpoolctl import threadpool_limits

    from src.evaluation.primeflow import projection

    out = dest / f"split_{pop.split}"
    original = read(Path(env["archive_root"]) / "exp_028" / out.name / "test_pca.json")
    with guard(out / ".projection.lock"):
        if not (out / "test_pca.json").exists():
            with tempfile.TemporaryDirectory(dir=dest) as temp:
                child = Path(temp) / out.name
                child.mkdir()
                torch.set_float32_matmul_precision("highest")
                with (
                    torch.inference_mode(),
                    threadpool_limits(limits=pop.cfg["evaluation"]["threads"]),
                ):
                    projection(pop, Path(temp), torch.device("cuda:0"))
                generated = read(child / "test_pca.json")
                save(
                    out / "pca_check.json",
                    {
                        "original": original,
                        "restored": generated,
                        "code": env["code"],
                        "device": torch.cuda.get_device_name(),
                    },
                )
                if generated != original:
                    raise ValueError("PRiMeFlow test projection differs from original")
                for file in ("test_pca.npz", "test_pca.json"):
                    os.replace(child / file, out / file)
        if (
            read(out / "test_pca.json") != original
            or sha(out / "test_pca.npz") != original["sha256"]
        ):
            raise ValueError("Different PRiMeFlow scoring basis")
    print("Verified original PCA", pop.split, original["sha256"], flush=True)


def score(env, split, dest):
    out = dest / f"split_{split}"
    pop, cfg, plan, _, _ = load_split(env, split, dest)
    if read(out / "plan.json") != plan:
        raise ValueError("Score inputs differ from fit stage")
    if env["source"] == 28:
        restore_projection(env, pop, dest)
    if env["stage"] == "projection":
        if env["source"] != 28:
            raise ValueError("A separate projection is only defined for PRiMeFlow")
        return
    training = read(out / "fit.json")
    if training["plan"] != tag(plan):
        raise ValueError("Wrong fit or missing source")
    for seed in env["runs"]:
        work = out / f"seed_{seed}"
        with guard(work / ".score.lock"):
            file = Path(env["scratch"]) / out.name / f"support_{seed}.npy"
            if sha(file) != training["supports"][str(seed)]:
                raise ValueError("Reconstruction changed")
            model = out / "models" / f"seed_{seed}.npz"
            if sha(model) != training["models"][str(seed)]:
                raise ValueError("Dictionary changed")
            with np.load(model) as saved:
                centers = saved["centers"]
            support = np.load(file, mmap_mode="r")
            for r in env["round_ids"]:
                folder = work / f"round_{r:02}"
                folder.mkdir(exist_ok=True)
                identity = work_id(env, plan, training, seed, r)
                if (folder / "done.json").exists():
                    checked_output(folder, identity)
                    continue
                groups = draw(plan, support, centers, seed, split, r)
                save(
                    folder / "cells.json",
                    {k: [len(v), hash_array(v)] for k, v in groups.items()},
                )
                item = evaluate(env, cfg, pop, groups, folder, r)
                del groups
                files = {
                    str(p.relative_to(folder)): sha(p)
                    for p in sorted(folder.rglob("*"))
                    if p.is_file()
                    and p.suffix in (".csv", ".json")
                    and p.name != "done.json"
                }
                save(folder / "done.json", dict(identity=identity, files=files, **item))
                print("Scored", env["name"], split, seed, r, item["scores"], flush=True)
            del support


def summary(env, dest):
    old = env["source"]
    batches = {}
    for split in env["splits"]:
        out = dest / f"split_{split}"
        plan = read(out / "plan.json")
        training = read(out / "fit.json")
        if tag(plan) != training["plan"] or plan["protocol"] != env["revision"]:
            raise ValueError("Different registered plan")
        expected = {k: v["output"] for k, v in plan["targets"].items()}
        for seed in env["seeds"]:
            for r in range(env["rounds"]):
                folder = out / f"seed_{seed}" / f"round_{r:02}"
                item = checked_output(folder, work_id(env, plan, training, seed, r))
                if {
                    k: v[0] for k, v in read(folder / "cells.json").items()
                } != expected:
                    raise ValueError(
                        "Condition coverage or generated cell count differs"
                    )
                batches[split, seed, r] = (item, folder)
    if old not in (19, 25, 28):
        from src.evaluation import pooled_adapter
    results = []
    for seed in env["seeds"]:
        rounds = []
        for r in range(env["rounds"]):
            batch = {s: batches[s, seed, r] for s in env["splits"]}
            if old == 28:
                row = {str(s): v[0] for s, v in batch.items()}
            elif old in (19, 25):
                row = mean([v[0] for v in batch.values()])
            else:
                row = pooled_adapter.summarize(batch)
            rounds.append(row)
        results.append(rounds)
    total = mean([mean(items) for items in results])
    if old in (19, 25, 28):
        # Respect original order of averaging, retaining each data set for PRiMeFlow.
        separate = {
            str(s): mean(
                [
                    mean([batches[s, seed, r][0] for r in range(env["rounds"])])
                    for seed in env["seeds"]
                ]
            )
            for s in env["splits"]
        }
        total = separate if old == 28 else mean(list(separate.values()))
        save(dest / "summary" / "by_split.json", separate)
    save(
        dest / "summary" / "rounds.json",
        dict(zip(map(str, env["seeds"]), results, strict=True)),
    )
    save(dest / "summary" / "mean.json", total)
    print("VERIFIED", len(batches), env["name"], total, flush=True)


def main():
    env = read(sys.argv[1])
    sys.path.insert(0, os.getcwd())
    root = Path(env["dest"])
    if env["stage"] == "summary":
        summary(env, root)
    else:
        for split in env["selected"]:
            (export if env["stage"] == "prepare" else score)(env, split, root)


if __name__ == "__main__":
    main()
