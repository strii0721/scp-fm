"""Prepare fixed line models and run a registered, read-only protocol audit."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import torch

from src.cli.fit_fixed_population import fit_id, fitted
from src.cli.pop_diagnosis import read, revision
from src.cli.preprocess import code_id, digest, exclusive
from src.data.fixed_population import line_data, original
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config, save_effective_config
from src.utils.io import atomic_json_save


def root(cfg):
    return Path("outputs") / cfg["runtime"]["exp_name"]


def job_id(cfg, name):
    worker = import_module(cfg["audit"]["module"])
    return digest(
        [
            cfg,
            fit_id(cfg, name),
            checksum(Path(worker.__file__)),
            code_id(
                "nn/population_sampler.py",
                "nn/gaussian_population.py",
                "nn/adjusted_population.py",
                "nn/interval_moments.py",
                "nn/stratified_population.py",
                "cli/fixed_population.py",
                *(("data/reserved_conditions.py",) if "reserved" in cfg else ()),
                *(
                    ("evaluation/block_retrieval.py",)
                    if "permutations" in cfg.get("audit", {})
                    and "dictionary" in cfg["audit"]
                    else ()
                ),
                *(
                    (
                        "evaluation/block_accuracy.py",
                        "evaluation/pop_bootstrap.py",
                        "evaluation/fixed_resampling.py",
                        "evaluation/pop_bootstrap_cpu.py",
                        "evaluation/pop_bootstrap_gpu.py",
                        "evaluation/block_reconstruction.py",
                    )
                    if "accuracy" in cfg
                    else ()
                ),
                *(
                    (
                        "nn/restore_blocks.py",
                        "nn/block_population.py",
                        "evaluation/repeated_scores.py",
                    )
                    if "dictionary" in cfg.get("audit", {})
                    else ()
                ),
                *(
                    ("nn/block_population.py", "evaluation/block_reconstruction.py")
                    if "dictionary" in cfg
                    else ()
                ),
                *(
                    (
                        "nn/spectral_population.py",
                        "cli/fit_spectrum.py",
                        "evaluation/spectral_reconstruction.py",
                        "evaluation/refine_scores.py",
                    )
                    if "spectrum" in cfg
                    else ()
                ),
            ),
        ]
    )


def verify(cfg, name, home):
    mark = read(home / "done.json")
    shared = Path(cfg["encoding"]["shared"]) / name
    meta = read(shared / "mixture.json")
    if (
        mark["identity"] != job_id(cfg, name)
        or meta["basis"] != mark["basis"]
        or meta["signature"] != fit_id(cfg, name)
    ):
        raise ValueError("Unmatched run")
    for key, h in mark["scores"].items():
        if checksum(home / key) != h:
            raise ValueError("Changed scores")


@torch.inference_mode()
def run(cfg, i, prepare):
    device = "cuda:0"
    data = line_data(cfg, i)
    home = root(cfg) / data.name
    with exclusive(home / "work.lock"):
        models, info = fitted(cfg, data, device)
        print("Training groups", info["counts"], flush=True)
        if prepare:
            return
        if (home / "done.json").exists():
            verify(cfg, data.name, home)
            return
        worker = import_module(cfg["audit"]["module"])
        files = worker.evaluate(cfg, data, models, i, home, device)
        atomic_json_save(
            {
                "identity": job_id(cfg, data.name),
                "revision": revision(),
                "basis": info["basis"],
                "scores": {str(f.name): checksum(f) for f in files},
            },
            home / "done.json",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--gpus", default="0")
    p.add_argument("--line", type=int)
    p.add_argument("--stage", choices=("all", "prepare", "report"), default="all")
    a = p.parse_args()
    cfg = load_config(a.config)
    if a.line is not None:
        run(cfg, a.line, a.stage == "prepare")
        return
    part, _, _, tau = original(cfg)
    names = [r["name"] for r in part["datasets"]]
    home = root(cfg)
    cards = a.gpus.split(",")
    if not all(t.isdecimal() for t in cards) or len(set(cards)) != len(cards):
        raise ValueError("Invalid GPU IDs")
    with exclusive(home / "task.lock"):
        if (home / "config.yaml").exists() and load_config(home / "config.yaml") != cfg:
            raise ValueError("Changed run settings")
        save_effective_config(cfg, home / "config.yaml")
        if a.stage != "report":

            def dispatch(g):
                for i in range(g, len(names), len(cards)):
                    print(names[i], cards[g], flush=True)
                    cmd = [
                        sys.executable,
                        "-m",
                        "src.cli.fixed_population",
                        "--config",
                        a.config,
                        "--line",
                        str(i),
                        "--stage",
                        a.stage,
                    ]
                    dest = Path("logs") / cfg["runtime"]["exp_name"] / f"{names[i]}.log"
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    with dest.open("a") as f:
                        subprocess.run(
                            cmd,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=cards[g]),
                            stdout=f,
                            stderr=subprocess.STDOUT,
                            check=True,
                        )

            with ThreadPoolExecutor(max_workers=len(cards)) as e:
                list(e.map(dispatch, range(len(cards))))
        if a.stage == "prepare":
            return
        for name in names:
            verify(cfg, name, home / name)
        import_module(cfg["audit"]["module"]).report(cfg, names, home, tau)


if __name__ == "__main__":
    main()
