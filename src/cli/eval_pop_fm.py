"""Standalone evaluation entrypoint for saved Pop-FM and SingleCellAE checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from src.cli.train_pop_ae import load_pop_autoencoder_checkpoint, resolve_device
from src.data.pop_dataset import DatasetHandle, load_dataset_handles
from src.evaluation.pop_fm_eval import run_experiment_1, run_experiment_2, save_eval_results
from src.nn.baselines import SingleCellAutoencoder
from src.nn.pop_autoencoder import PopAutoencoder
from src.utils.config import load_config, resolve_exp_dirs
from src.utils.logging import setup_logger
from src.utils.seed import set_seed


def evaluate_saved_models(
    cfg: dict[str, Any],
    handles: list[DatasetHandle],
    output_dir: Path,
    device: torch.device,
    logger: Any,
    pop_model: PopAutoencoder | None = None,
    sc_model: SingleCellAutoencoder | None = None,
) -> Path:
    """Run enabled Pop-FM evaluation experiments (Exp 1 and/or Exp 2)."""
    dry_run = bool(cfg.get("runtime", {}).get("dry_run", False))
    pipe_cfg = cfg.get("pipeline", {})
    do_exp1 = bool(pipe_cfg.get("run_exp1", True))
    do_exp2 = bool(pipe_cfg.get("run_exp2", True))

    seed = int(cfg.get("seed", 42))
    gene_dim = int(handles[0].mmap_x.shape[1])
    handles_by_name = {h.name: h for h in handles}
    ckpt_dir = output_dir / "checkpoints"

    if pop_model is None:
        ckpt_override = pipe_cfg.get("pop_ae_checkpoint")
        if ckpt_override:
            ckpt_path = Path(ckpt_override)
        else:
            best_ckpt = ckpt_dir / "pop_autoencoder_best.pt"
            ckpt_path = best_ckpt if best_ckpt.exists() else (ckpt_dir / "pop_autoencoder_last.pt")
        pop_model = load_pop_autoencoder_checkpoint(ckpt_path, gene_dim=gene_dim, model_cfg=cfg["model"], device=device)

    sc_ckpt_override = pipe_cfg.get("sc_ae_checkpoint")
    sc_ckpt_path = Path(sc_ckpt_override) if sc_ckpt_override else (ckpt_dir / "single_cell_ae.pt")
    if do_exp2 and sc_model is None and sc_ckpt_path.exists():
        sc_model = SingleCellAutoencoder(
            gene_dim=gene_dim,
            latent_dim=int(cfg["model"].get("latent_dim", 512)),
            hidden_dim=int(cfg["model"].get("enc_hidden_dim", 768)),
        ).to(device)
        sc_model.load_state_dict(torch.load(sc_ckpt_path, map_location=device, weights_only=True))

    eval_cfg = cfg.get("eval", {})
    exp1_res: dict[str, Any] | None = None
    exp2_res: dict[str, Any] | None = None

    if do_exp1:
        exp1_cfg = dict(eval_cfg["exp1"])
        if dry_run:
            exp1_cfg["sample_sizes"] = [32, 64]
            exp1_cfg["num_draws"] = 4
            exp1_cfg["decode_draws"] = 2
            exp1_cfg["pool_decode_draws"] = 2
            exp1_cfg["ode_steps"] = 4
            exp1_cfg["targets"] = exp1_cfg["targets"][:2]
        exp1_res = run_experiment_1(
            model=pop_model,
            handles_by_name=handles_by_name,
            exp1_cfg=exp1_cfg,
            device=device,
            logger=logger,
            seed=seed,
        )

    if do_exp2:
        exp2_cfg = dict(eval_cfg["exp2"])
        if dry_run:
            exp2_cfg["ode_steps"] = 4
            exp2_cfg["eval_max_cells"] = 128
            trimmed_handles: dict[str, DatasetHandle] = {}
            for ds_name, h in handles_by_name.items():
                sub_meta = dict(h.meta)
                sub_meta["target_conditions"] = list(h.meta["target_conditions"][:2])
                trimmed_handles[ds_name] = DatasetHandle(
                    name=h.name,
                    root=h.root,
                    mmap_x=h.mmap_x,
                    meta=sub_meta,
                    stats=h.stats,
                )
            handles_eval = trimmed_handles
        else:
            handles_eval = handles_by_name

        exp2_res = run_experiment_2(
            model=pop_model,
            sc_baseline=sc_model,
            handles_by_name=handles_eval,
            exp2_cfg=exp2_cfg,
            device=device,
            logger=logger,
            seed=seed,
        )

    return save_eval_results(output_dir=output_dir, exp1_results=exp1_res, exp2_results=exp2_res)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Pop-FM checkpoints.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    args, unknown = parser.parse_known_args(argv)

    cfg = load_config(args.config, overrides=unknown)
    set_seed(int(cfg.get("seed", 42)))

    _, out_dir, log_dir = resolve_exp_dirs(cfg)
    logger = setup_logger("scp_fm.eval", log_file=log_dir / "eval.log")
    try:
        handles = load_dataset_handles(cfg["data"]["processed_root"], cfg["data"]["datasets"])
        device = resolve_device(cfg)
        eval_dir = evaluate_saved_models(cfg=cfg, handles=handles, output_dir=out_dir, device=device, logger=logger)
        logger.info("Evaluation reports written to %s", eval_dir)
    except Exception:
        logger.exception("Fatal error during evaluation")
        raise


if __name__ == "__main__":
    main()
