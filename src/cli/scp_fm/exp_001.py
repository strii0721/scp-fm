"""SCP-FM EXP_001: true out-of-condition perturbation prediction on CellFlow Norman."""

import argparse
from pathlib import Path

import torch

from src.cli.scp_fm.epsilon_sc_train import fit
from src.data.scp_fm.epsilon_cellflow import prepare
from src.review.epsilon.shared import guard, read, save, tag
from src.utils.config import load_config
from src.utils.scp_archive import relocated


def check_training(cfg, out):
    for fold in cfg["cellflow"]["splits"]:
        for seed in cfg["seeds"]:
            path = out / f"split_{fold}/seed_{seed}/trained.json"
            if not path.exists() or read(path)["run_id"] != tag([cfg, fold, seed]):
                raise ValueError(f"Incomplete training: {path}")


def partition(cfg, jobs, index, count):
    all_jobs = [(s, seed) for seed in cfg["seeds"] for s in cfg["cellflow"]["splits"]]
    chosen = (
        all_jobs
        if jobs == "all"
        else [tuple(map(int, token.split(":"))) for token in jobs.split(",")]
    )
    if (
        not chosen
        or len(set(chosen)) != len(chosen)
        or not set(chosen).issubset(all_jobs)
    ):
        raise ValueError("Expected unique registered split:seed pairs")
    return chosen[index::count]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/experiments/scp_fm/exp_001.yaml")
    p.add_argument("--project", type=Path, default=Path.cwd())
    p.add_argument(
        "--stage",
        choices=("prepare", "train", "predict", "score", "summary"),
        required=True,
    )
    p.add_argument("--jobs", default="all")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    cfg = load_config(args.config)
    project = args.project.resolve()
    out = project / cfg["runtime"]["output_root"] / cfg["runtime"]["exp_name"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").is_file():
        stored = read(out / "config.json")
        if relocated(stored) != cfg:
            raise ValueError("Output directory belongs to another configuration")
        cfg = stored  # archived checkpoints are keyed by their unmodified config
    if args.stage == "prepare":
        with guard(out / ".prepare"):
            if (out / "config.json").exists() and cfg != read(out / "config.json"):
                raise ValueError("Output directory belongs to another configuration")
            save(out / "config.json", cfg)
            save(out / "plan.json", prepare(cfg, project))
        return
    if cfg != read(out / "config.json") or set(
        map(int, read(out / "plan.json"))
    ) != set(cfg["cellflow"]["splits"]):
        raise ValueError("Missing or incomplete preparation")
    if args.stage != "train":
        check_training(cfg, out)
        from src.evaluation.epsilon_cellflow import generate, score, summary
    if args.stage == "summary":
        summary(cfg, project, out)
        return
    device = torch.device("cuda")
    if args.stage in ("train", "predict"):
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision("highest")
    for split, seed in partition(cfg, args.jobs, args.worker, args.workers):
        dest = out / f"split_{split}/seed_{seed}"
        with guard(dest / ".job"):
            if args.stage == "train":
                fit(cfg, project, split, seed, dest, device)
            elif args.stage == "predict":
                generate(cfg, project, split, seed, dest, device)
            else:
                score(cfg, project, split, seed, dest)


if __name__ == "__main__":
    main()
