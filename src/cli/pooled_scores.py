"""Score exact-size samples from decoder batches and aggregate benchmark results."""

import subprocess

import numpy as np

from src.cli.preprocess import digest
from src.cli.reconstruction import _read
from src.data.pooled_sampling import make_plan, reconstruct, save_output
from src.evaluation import pooled_adapter
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save

TABLES = ("results.csv", "agg_results.csv", "coverage.json")


def _revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def _check(directory, identity=None):
    record = _read(directory / "done.json")
    if identity is not None and (
        record["identity"] != identity
        or not (directory / "reconstructed.npz").is_file()
    ):
        raise ValueError(f"Incompatible pooled result at {directory}")
    for name in TABLES:
        if checksum(directory / name) != record["artifacts"][name]:
            raise ValueError(f"Modified table at {directory}")
    return record["scores"], directory


def run(cfg, spec, pop, model, device, meta, folder):
    evaluation = dict(cfg["evaluation"], target_cells=spec["target_cells"])
    evaluation_cfg = dict(cfg, evaluation=evaluation)
    stamp = dict(meta, protocol=spec, revision=_revision())
    for r in range(evaluation["rounds"]):
        dest = folder / f"round_{r:02d}"
        dest.mkdir(exist_ok=True)
        marker = dest / "done.json"
        identity = digest([stamp, r])
        if marker.exists():
            _check(dest, identity)
            continue
        plan = make_plan(pop, spec, evaluation["seed"], r)
        if spec.get("full_input"):
            from src.data.full_input import reconstruct_full

            values, plan = reconstruct_full(
                model, pop, plan, meta["seed"], evaluation["seed"], r, device
            )
        else:
            values = reconstruct(
                model,
                pop,
                plan,
                meta["seed"],
                evaluation["seed"],
                r,
                device,
                spec["generation_batch_size"],
            )
        scores = pooled_adapter.evaluate(pop, values, dest, evaluation_cfg, r)
        save_output(dest / "reconstructed.npz", values, plan)
        del values
        record = {
            "round": r,
            "identity": identity,
            "scores": scores,
            "artifacts": {
                n: checksum(dest / n) for n in (*TABLES, "reconstructed.npz")
            },
        }
        atomic_json_save(record, marker)
        print(f"split={pop.split} seed={meta['seed']} round={r} {scores}", flush=True)
    atomic_json_save(stamp, folder / "done.json")


def mean(rows):
    if isinstance(rows[0], dict):
        if any(row.keys() != rows[0].keys() for row in rows):
            raise ValueError("Different metrics across conditions or splits")
        return {k: mean([row[k] for row in rows]) for k in rows[0]}
    if not np.isfinite(rows).all():
        raise ValueError("Invalid round scores")
    return float(np.mean(rows))


def _sampled(source, split):
    # The single X is unchanged. Reuse its original scores exactly once per round.
    if (source / f"split_{split}" / "sampled").is_dir():
        return source / f"split_{split}" / "sampled"
    shared = source.parent / "sampled"
    return shared / f"split_{split}" if (shared / f"split_{split}").is_dir() else shared


def summarize(cfg, spec, source, dest):
    splits = cfg[cfg["benchmark"]]["splits"]
    prior = _read(source / "prepared.json")
    revision = _revision()
    models, results = [], {}
    for seed in [None, *cfg["seeds"]]:
        paths = {}
        for split in splits:
            if seed is None:
                paths[split] = _sampled(source, split), None
                continue
            folder = dest / f"split_{split}" / "runs" / f"seed_{seed}"
            meta = _read(folder / "model.json")
            weights = (
                source
                if spec["checkpoints"] == "restore"
                else source.parent / "pooled" / source.name
            )
            if (
                meta["plan"] != prior["plans"][str(split)]
                or meta["seed"] != seed
                or meta["split"] != split
                or checksum(weights / folder.relative_to(dest) / "best.pt")
                != meta["checkpoint"]
            ):
                raise ValueError(f"Mismatched checkpoint in {folder}")
            stamp = dict(meta, protocol=spec, revision=revision)
            if _read(folder / "done.json") != stamp:
                raise ValueError(f"Different pooled protocol in {folder}")
            paths[split] = folder, stamp
        rows = []
        for r in range(cfg["evaluation"]["rounds"]):
            by_split = {
                s: _check(p / f"round_{r:02d}", digest([st, r]) if st else None)
                for s, (p, st) in paths.items()
            }
            rows.append(pooled_adapter.summarize(by_split))
        if seed is None:
            sampled = mean(rows)
        else:
            models.append(mean(rows))
        results[str(seed) if seed else "sampled"] = rows
    summary = {
        "pop": mean(models),
        "sampled": sampled,
        "by_seed": models,
        "seeds": cfg["seeds"],
        "protocol": spec,
        "revision": revision,
    }
    root = dest / "summary"
    root.mkdir(exist_ok=True)
    atomic_json_save(results, root / "rounds.json")
    atomic_json_save(summary, root / "mean.json")
    print(summary, flush=True)
