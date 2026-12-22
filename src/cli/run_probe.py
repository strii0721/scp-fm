"""EXP_014: one paired job per fold, cell line and training seed."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import itertools
import json
import math
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from src.cli import probe_inputs
from src.cli.eval_pop_fm import expected_draws
from src.cli.preprocess import code_id, digest, read_manifest
from src.cli.probe_control import initial_hashes, verify_control
from src.cli.train_pop_ae import stop_reason
from src.cli.train_probe import fit_probes, make_probe
from src.data.pop_dataset import CellLine
from src.data.probe_features import ProbeFeatures, PseudobulkFeatures
from src.evaluation.correlation_probe import evaluate, summarize
from src.evaluation.probe_comparison import write_pairs
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config, save_effective_config
from src.utils.io import atomic_json_save


def paths(cfg):
    rt = cfg["runtime"]
    return (
        Path(rt["output_root"]) / rt["exp_name"],
        Path(rt["log_root"]) / rt["exp_name"],
    )


def job_name(job):
    case, li, seed = job
    return f"{case}_line{li}_{seed}"


def jobs(cfg):
    # Group by line for local matrix-cache reuse.
    return [
        (case, li, seed)
        for li, case, seed in itertools.product(
            range(len(cfg["preprocess"]["datasets"])), cfg["cases"], cfg["seeds"]
        )
    ]


def run_area(path, pseudobulk):
    return path / "pseudobulk" if pseudobulk else path


def fingerprint(cfg, root, *, archived=False):
    stable = {k: v for k, v in cfg.items() if k != "runtime"}
    stable["preprocess"] = {
        k: v for k, v in cfg["preprocess"].items() if k != "output_root"
    }
    if archived:
        code = stable.pop("population_archive")["code_sha256"]
    else:
        code = code_id(
            "cli/probe_control.py",
            "evaluation/probe_comparison.py",
            "cli/run_probe.py",
            "cli/train_probe.py",
            "cli/train_pop_ae.py",
            "cli/probe_inputs.py",
            "data/probe_features.py",
            "data/pop_dataset.py",
            "nn/pop_encoder.py",
            "evaluation/correlation_probe.py",
            "evaluation/pop_fm_eval.py",
            "evaluation/pop_stats.py",
        )
    return digest([code, stable, checksum(root / "data/probe_inputs.json")])


def compatible(cfg, root, record, signature, pseudobulk):
    if record["fingerprint"] == signature:
        return True
    archive = cfg.get("population_archive")
    return (
        not pseudobulk
        and archive is not None
        and record["revision"] == archive["revision"]
        and record["fingerprint"] == fingerprint(cfg, root, archived=True)
    )


def plan(cfg, root, manifest, case, li, seed):
    """Resolve archived sample keys by the original cell-line order, including control gaps."""
    stored = probe_inputs.test_draws(cfg, case, seed)
    line = manifest["datasets"][li]["name"]
    expected = expected_draws(cfg, root / "data", manifest, case)
    labels = []
    batches = []
    for key, (which, label, _, ids) in expected.items():
        if which != line:
            continue
        if not np.array_equal(ids, stored[key]):
            raise ValueError(f"Changed X/Y test indices at {case}/{key}")
        labels.append(label)
        batches.append(stored[key])
    if len(labels) < 2:
        raise ValueError("A matched comparison needs other test conditions")
    return labels, np.stack(batches)


@torch.inference_mode()
def test_probes(cfg, job, line, selected, encoders, labels, ids, dest, device):
    case, _, seed = job
    shape = (*ids.shape[:2], ids.shape[2], ids.shape[3], len(selected))
    observed = np.empty(shape, dtype=np.float32)
    for i, pair in enumerate(ids):
        observed[i] = line.x[pair[..., None], selected]
    np.savez_compressed(
        dest / "test.npz", labels=labels, selected=selected, ids=ids, observed=observed
    )
    model = make_probe(cfg, pseudobulk="pseudobulk" in encoders).to(device).eval()
    bs = cfg["evaluation"]["batch_size"]
    for source, encoder in encoders.items():
        folder = dest / source
        model.load_state_dict(
            torch.load(folder / "best.pt", map_location=device, weights_only=True)
        )
        outputs = []
        for pair in ids:
            parts = []
            for start in range(0, len(pair[0]), bs):
                cells = torch.from_numpy(line.x[pair[0, start : start + bs]]).to(device)
                parts.append(model(encoder(cells)).cpu().numpy())
            outputs.append(np.concatenate(parts))
        pred = np.stack(outputs)
        np.save(folder / "predictions.npy", pred)
        rows = evaluate(
            predictions=pred,
            x=observed[:, 0],
            y=observed[:, 1],
            labels=labels,
            case=case,
            seed=seed,
            line=line.name,
            source=source,
        )
        atomic_json_save(rows, folder / "scores.json")


def run_one(cfg, job, manifest, dest, device, revision, signature, *, pseudobulk=False):
    root, _ = paths(cfg)
    case, li, seed = job
    fi = cfg["cases"].index(case)
    record = {
        "job": job,
        "fingerprint": signature,
        "revision": revision,
        "host": socket.gethostname(),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "started": time.time(),
        "gpu_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
    }
    atomic_json_save(record, dest / "started.json")
    save_effective_config(cfg, dest / "config.yaml")
    entry = manifest["datasets"][li]
    line = CellLine(
        entry, root / "data", cfg["preprocess"], case, fi, len(manifest["genes"])
    )
    with np.load(line.stats_path) as stats:
        selected = stats["selected"].copy()
    chunk_size = cfg["probe"]["chunk_size"]
    if pseudobulk:
        encoders = {"pseudobulk": lambda cells: cells.mean(dim=1)}
        caches = {"pseudobulk": PseudobulkFeatures(line, selected, device, chunk_size)}
    else:
        encoders = {
            s: probe_inputs.load_encoder(cfg, case, seed, s) for s in cfg["sources"]
        }
        caches = {
            s: ProbeFeatures(line, enc, selected, device, chunk_size)
            for s, enc in encoders.items()
        }
    # Compare cached features to a direct calculation from the original cells.
    idx = torch.from_numpy(line.train[0][: cfg["cells"]][None]).to(device)
    sample = torch.from_numpy(line.x[idx.cpu().numpy()]).to(device)
    for s, model in encoders.items():
        torch.testing.assert_close(
            caches[s].population(idx), model(sample), rtol=1e-4, atol=1e-5
        )
    print(job, line.name, list(encoders), "inputs verified", flush=True)
    fits = fit_probes(cfg, line, caches, seed, fi, li, dest, device)
    del caches
    labels, ids = plan(cfg, root, manifest, *job)
    test_probes(cfg, job, line, selected, encoders, labels, ids, dest, device)
    files = ["config.yaml", "validation.npy", "test.npz"]
    files.extend(
        f"{source}/{f}"
        for source in encoders
        for f in ("best.pt", "history.json", "predictions.npy", "scores.json")
    )
    record.update(
        line=line.name,
        ended=time.time(),
        fits=fits,
        files={f: checksum(dest / f) for f in files},
    )
    atomic_json_save(record, dest / "done.json")
    print("Finished", job, flush=True)


def work(cfg, queue, resume, *, pseudobulk=False):
    root, logs = paths(cfg)
    logs = run_area(logs, pseudobulk)
    manifest = read_manifest(root / "data")
    signature = fingerprint(cfg, root)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (logs / "runs").mkdir(parents=True, exist_ok=True)
    for job in queue:
        name = job_name(job)
        dest = run_area(root, pseudobulk) / "runs" / name
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (dest / "done.json").exists():
                saved = json.loads((dest / "done.json").read_text())
                if not compatible(cfg, root, saved, signature, pseudobulk):
                    raise ValueError(f"Incompatible job: {name}")
                continue
            if (dest / "started.json").exists() and not resume:
                raise ValueError(
                    f"Use --resume to restart unfinished matched fit {name}"
                )
            print(os.environ["CUDA_VISIBLE_DEVICES"], "starting", name, flush=True)
            with (
                (logs / "runs" / f"{name}.log").open("a", buffering=1) as stream,
                contextlib.redirect_stdout(stream),
                contextlib.redirect_stderr(stream),
            ):
                try:
                    run_one(
                        cfg,
                        job,
                        manifest,
                        dest,
                        torch.device("cuda:0"),
                        revision,
                        signature,
                        pseudobulk=pseudobulk,
                    )
                except BaseException:
                    traceback.print_exc()
                    raise


def verified_rows(cfg, manifest, root, job, signature, recheck, *, pseudobulk=False):
    case, li, seed = job
    name = job_name(job)
    dest = run_area(root, pseudobulk) / "runs" / name
    sources = ["pseudobulk"] if pseudobulk else cfg["sources"]
    done = json.loads((dest / "done.json").read_text())
    line = manifest["datasets"][li]["name"]
    if (
        tuple(done["job"]) != job
        or done["line"] != line
        or not compatible(cfg, root, done, signature, pseudobulk)
        or set(done["fits"]) != set(sources)
        or any(checksum(dest / f) != h for f, h in done["files"].items())
    ):
        raise ValueError(f"Stale or damaged run: {name}")
    labels, ids = plan(cfg, root, manifest, *job)
    with np.load(dest / "test.npz") as test:
        np.testing.assert_array_equal(test["ids"], ids)
        np.testing.assert_array_equal(test["labels"], labels)
        with np.load(root / "data" / line / f"{case}.npz") as stats:
            np.testing.assert_array_equal(test["selected"], stats["selected"])
        if recheck:
            observed = test["observed"]
    initial = set()
    hashes = {}
    rows = []
    for source in sources:
        folder = dest / source
        fit = done["fits"][source]
        history = json.loads((folder / "history.json").read_text())
        best = min(history, key=lambda h: h["validation"])
        if (
            len(history) != fit["epochs"]
            or best["epoch"] != fit["best_epoch"]
            or best["validation"] != fit["validation"]
            or not fit["stop_reason"]
            or stop_reason(history, cfg["train"]) != fit["stop_reason"]
            or fit["validation_sha256"] != array_hash(dest / "validation.npy")
        ):
            raise ValueError(f"Wrong model selection at {folder}")
        initial.add(fit["initial_sha256"])
        for h in history:
            if hashes.setdefault(h["epoch"], h["draw_sha256"]) != h["draw_sha256"]:
                raise ValueError(f"Unpaired training data at {folder}")
        entries = json.loads((folder / "scores.json").read_text())
        if [(r["condition"], r["repeat"]) for r in entries] != list(
            itertools.product(labels, range(cfg["evaluation"]["repeats"]))
        ) or any(
            (r["case"], r["seed"], r["line"], r["source"]) != (case, seed, line, source)
            for r in entries
        ):
            raise ValueError(f"Incomplete test data in {folder}")
        if recheck:
            # Reproduce all matched and mismatched scores without a GPU or raw data.
            fresh = evaluate(
                predictions=np.load(folder / "predictions.npy"),
                x=observed[:, 0],
                y=observed[:, 1],
                labels=labels,
                case=case,
                seed=seed,
                line=line,
                source=source,
            )
            for old, new in zip(entries, fresh, strict=True):
                compare_row(old, new)
        rows.extend(entries)
    if len(initial) != 1:
        raise ValueError(f"Unmatched MLP initializations at {dest}")
    return rows, done


def array_hash(path):
    import hashlib

    return hashlib.sha256(np.load(path)).hexdigest()


def compare_row(left, right):
    for key, value in right.items():
        if key == "others":
            for a, b in zip(left[key], value, strict=True):
                compare_row(a, b)
        elif isinstance(value, float):
            if left[key] is None or not math.isclose(
                left[key], value, rel_tol=1e-10, abs_tol=1e-12
            ):
                raise ValueError(f"Different recomputed error: {key}")
        elif left[key] != value:
            raise ValueError(f"Different test labels or masks: {key}")


def report(cfg, manifest, recheck, *, pseudobulk=False):
    import tempfile

    from src.cli.eval_pop_fm import write_csv

    root, _ = paths(cfg)
    signature = fingerprint(cfg, root)
    rows, training = [], []
    pseudobulk = pseudobulk or (root / "pseudobulk/runs").is_dir()
    hashes = (
        {seed: initial_hashes(cfg, seed) for seed in cfg["seeds"]} if pseudobulk else {}
    )
    for job in jobs(cfg):
        matched, done = verified_rows(cfg, manifest, root, job, signature, recheck)
        rows.extend(matched)
        fits = dict(done["fits"])
        if pseudobulk:
            control, pb_done = verified_rows(
                cfg, manifest, root, job, signature, recheck, pseudobulk=True
            )
            pop_dir = root / "runs" / job_name(job)
            pb_dir = root / "pseudobulk/runs" / job_name(job)
            verify_control(pop_dir, done, pb_dir, pb_done, hashes[job[2]])
            rows.extend(control)
            fits.update(pb_done["fits"])
        for source, item in fits.items():
            training.append(
                {
                    "case": job[0],
                    "line": done["line"],
                    "seed": job[2],
                    "source": source,
                    **item,
                }
            )
    dest = root / "summary"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) if recheck else dest
        if pseudobulk:
            write_pairs(rows, cfg["sources"], out)
        metrics = summarize(rows, out)
        write_csv(out / "training.csv", training)
        if recheck:
            for p in out.iterdir():
                if p.read_bytes() != (dest / p.name).read_bytes():
                    raise ValueError(f"Changed summary: {p.name}")
    print(
        f"{len(training)} models, {len(rows)} predictions verified", metrics, flush=True
    )
    return metrics


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--gpus")
    parser.add_argument(
        "--pseudobulk",
        action="store_true",
        help="fit only the shared mean-expression control or report all four groups",
    )
    parser.add_argument("--case")
    parser.add_argument("--line", type=int, help="zero-based dataset index")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--resume", action="store_true", help="restart incomplete jobs only"
    )
    mode = parser.add_mutually_exclusive_group()
    for option in ("list", "report", "verify", "prepare", "worker"):
        mode.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.cache:
        cfg["preprocess"]["output_root"] = str(args.cache)
    queue = [
        j
        for j in jobs(cfg)
        if all(
            v is None or v == actual
            for v, actual in zip((args.case, args.line, args.seed), j, strict=True)
        )
    ]
    if not queue:
        parser.error("No matching probe training jobs")
    if args.list:
        print("\n".join(map(job_name, queue)))
        return
    if args.worker:
        work(cfg, queue, args.resume, pseudobulk=args.pseudobulk)
        return
    manifest = probe_inputs.prepare_inputs(cfg)
    if args.prepare:
        print("Frozen inputs ready", manifest["data_id"])
        return
    if args.report or args.verify:
        report(cfg, manifest, args.verify, pseudobulk=args.pseudobulk)
        return
    if args.pseudobulk:
        root, _ = paths(cfg)
        signature = fingerprint(cfg, root)
        for job in queue:
            pop = root / "runs" / job_name(job) / "done.json"
            saved = json.loads(pop.read_text())
            if tuple(saved["job"]) != job or not compatible(
                cfg, root, saved, signature, False
            ):
                raise ValueError(f"Missing matching Pop-FM results at {pop}")
    gpus = (args.gpus or "").split(",")
    if not all(g.isdigit() for g in gpus) or len(set(gpus)) != len(gpus):
        parser.error("Specify unique GPU indices with --gpus")
    workers = [
        subprocess.Popen(
            [sys.executable, "-m", "src.cli.run_probe", *sys.argv[1:], "--worker"],
            env=dict(
                os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=g
            ),
        )
        for g in gpus[: len(queue)]
    ]
    statuses = [worker.wait() for worker in workers]
    if any(statuses):
        raise SystemExit("A probe worker failed. Inspect the per-job logs.")


if __name__ == "__main__":
    main()
