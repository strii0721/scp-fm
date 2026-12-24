"""PerturbDiff HepG2 evaluation with paired fixed and observed output sizes."""

import csv

import numpy as np
import torch

from src.cli.preprocess import digest, exclusive
from src.cli.reconstruction import (
    _artifacts,
    _average,
    _fit_model,
    _load,
    _plan,
    _read,
    launch,
)
from src.evaluation.perturbdiff import METRICS, evaluate
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


@torch.inference_mode()
def generate(pop, model, cfg, seed, r, device):
    """Decode once per condition. Both sizes use the same prefix of cell noises."""
    model.eval()
    output = {}
    for j, (label, rows) in enumerate(pop.inputs[r].items()):
        x = torch.from_numpy(pop.data.x[rows]).unsqueeze(0).to(device)
        size = max(pop.cells, len(pop.data.test[label]))
        rng = np.random.default_rng(
            [cfg["evaluation"]["seed"], 1, pop.split, seed, r, j]
        )
        noise = rng.standard_normal((1, size, x.shape[-1]), dtype=np.float32)
        pred = model(x, torch.from_numpy(noise).to(device))
        if pred.shape != noise.shape:
            raise ValueError("Invalid expression shape")
        output[label] = pred[0].cpu().numpy()
    return output


def _files(folder, generated):
    files = _artifacts(folder, generated)
    if generated:
        for name, sha in _artifacts(folder / "matched", False).items():
            files[f"matched/{name}"] = sha
    return files


def _rounds(pop, cfg, dest, identity, seed=None, model=None, device=None):
    threads = cfg["evaluation"]["threads"]
    meta = {"identity": identity, "seed": seed, "split": pop.split}
    generated = model is not None
    if generated:
        meta.update(
            checkpoint=checksum(dest / "best.pt"),
            best_epoch=_read(dest / "fit.json")["best_epoch"],
        )
    for r in range(cfg["evaluation"]["rounds"]):
        folder = dest / f"round_{r:02d}"
        folder.mkdir(exist_ok=True, parents=True)
        marker = folder / "done.json"
        key = digest([meta, r])
        if marker.exists():
            old = _read(marker)
            if old["identity"] != key or old["artifacts"] != _files(folder, generated):
                raise ValueError(f"Incompatible or modified evaluation in {folder}")
            continue
        record = {"identity": key, "round": r}
        fixed = None
        if generated:
            output = generate(pop, model, cfg, seed, r, device)
            # Each slice stores max(128, |Z|) outputs in their original order.
            np.savez_compressed(
                folder / "reconstructed.npz",
                expression=np.concatenate(list(output.values())),
                labels=list(output),
                offsets=np.cumsum([0, *map(len, output.values())]),
            )
            fixed = {k: block[: pop.cells] for k, block in output.items()}
            matched = {k: block[: len(pop.data.test[k])] for k, block in output.items()}
            record["matched"] = evaluate(pop, matched, folder / "matched", r, threads)
        record["scores"] = evaluate(pop, fixed, folder, r, threads)
        record["artifacts"] = _files(folder, generated)
        atomic_json_save(record, marker)
        print(f"seed={seed} round={r} {record['scores']}", flush=True)
    atomic_json_save(meta, dest / "done.json")


def _summary(cfg, out, shared, shared_id, plan_id):
    table = []
    scores = {"sampled": [], "pop": [], "matched": []}
    for seed in [None, *cfg["seeds"]]:
        dest = shared if seed is None else out / "split_1" / "runs" / f"seed_{seed}"
        key = shared_id if seed is None else digest([plan_id, seed])
        meta = _read(dest / "done.json")
        if (meta["seed"], meta["split"], meta["identity"]) != (seed, 1, key):
            raise ValueError(f"Invalid run in {dest}")
        if seed is not None and meta["checkpoint"] != checksum(dest / "best.pt"):
            raise ValueError("Checkpoint changed")
        series = (
            {"sampled": "scores"}
            if seed is None
            else {"pop": "scores", "matched": "matched"}
        )
        draws = {group: [] for group in series}
        for r in range(cfg["evaluation"]["rounds"]):
            folder = dest / f"round_{r:02d}"
            rec = _read(folder / "done.json")
            if (
                rec["round"] != r
                or rec["identity"] != digest([meta, r])
                or rec["artifacts"] != _files(folder, seed is not None)
            ):
                raise ValueError(f"Round changed in {folder}")
            for group, field in series.items():
                values = rec[field]
                table.append([group, seed, r, *(values[k] for k in METRICS)])
                draws[group].append(values)
        for group, values in draws.items():
            mean = _average(values, METRICS)
            scores[group].append(mean)
            table.append([group, seed, "mean", *mean.values()])
    result = {k: _average(v, METRICS) for k, v in scores.items()}
    summary = out / "summary"
    summary.mkdir(exist_ok=True)
    with (summary / "scores.tmp").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "seed", "round", *METRICS])
        writer.writerows(table)
        writer.writerows([k, "mean", "mean", *v.values()] for k, v in result.items())
    (summary / "scores.tmp").replace(summary / "scores.csv")
    atomic_json_save(result, summary / "mean.json")
    print(cfg["runtime"]["exp_name"], result, flush=True)
    return result


def execute(args, cfg, out, stamp, log, cards):
    if cfg["perturbdiff"]["splits"] != [1]:
        raise ValueError("PerturbDiff uses one HepG2 holdout")
    folder = out / "split_1"
    plan = _read(folder / "plan.json")
    key = stamp["plans"]["1"]
    if digest(plan) != key:
        raise ValueError("Modified sampling plan")
    # A model-independent identity ensures X is evaluated once across both losses.
    del plan["signature"]
    shared_id = digest([stamp["revision"], plan, cfg["evaluation"], cfg["cells"]])
    shared = out.parent / "sampled"
    if args.stage in {"run", "train", "reference", "all"}:
        pop = _load(cfg, 1)
        if _plan(pop, cfg, folder, stamp["signature"]) != key:
            raise ValueError("Different reconstruction inputs")
    if args.stage in {"reference", "all"}:
        with exclusive(shared / ".reference.lock"):
            _rounds(pop, cfg, shared, shared_id)
    if args.stage in {"run", "train"}:
        with exclusive(out / f".split-1-seed-{args.seed}.lock"):
            dest = folder / "runs" / f"seed_{args.seed}"
            identity = digest([key, args.seed])
            device = torch.device("cuda:0")
            model, _ = _fit_model(cfg, pop, dest, identity, args.seed, device)
            if args.stage == "run":
                _rounds(pop, cfg, dest, identity, args.seed, model, device)
    if args.stage == "all":
        launch(args.config, cfg, log, cards)
    if args.stage in {"all", "summary"}:
        _summary(cfg, out, shared, shared_id, key)
