"""Config-driven Pop-FM validation runner supporting decoupled EXP_001 and EXP_002 stages."""

from __future__ import annotations

import argparse

from src.cli.eval_pop_fm import evaluate_saved_models
from src.cli.train_pop_ae import (
    load_pop_autoencoder_checkpoint,
    resolve_device,
    train_models,
    train_single_cell_baseline,
)
from src.data.pop_dataset import load_dataset_handles
from src.nn.baselines import SingleCellAutoencoder
from src.nn.pop_autoencoder import PopAutoencoder
from src.utils.config import load_config, resolve_exp_dirs, save_effective_config
from src.utils.logging import setup_logger
from src.utils.seed import set_seed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run configured Pop-FM validation experiment.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    args, unknown = parser.parse_known_args(argv)

    cfg = load_config(args.config, overrides=unknown)
    set_seed(int(cfg.get("seed", 42)))

    exp_name, out_dir, log_dir = resolve_exp_dirs(cfg)
    logger = setup_logger(f"scp_fm.{exp_name}", log_file=log_dir / "run.log")
    save_effective_config(cfg, out_dir / "effective_config.yaml")
    logger.info("Starting experiment %s | output_dir=%s | log_dir=%s", exp_name, out_dir, log_dir)

    pipe_cfg = cfg.get("pipeline", {})
    train_pop = bool(pipe_cfg.get("train_pop_ae", True))
    train_sc = bool(pipe_cfg.get("train_single_cell_ae", False))

    try:
        handles = load_dataset_handles(cfg["data"]["processed_root"], cfg["data"]["datasets"])
        gene_dim = int(handles[0].mmap_x.shape[1])
        device = resolve_device(cfg)

        pop_model: PopAutoencoder
        if train_pop:
            pop_model, _ = train_models(
                cfg=cfg,
                handles=handles,
                output_dir=out_dir,
                device=device,
                logger=logger,
                log_dir=log_dir,
                run_sc_baseline=False,
            )
        else:
            ckpt_path = pipe_cfg.get("pop_ae_checkpoint")
            if not ckpt_path:
                raise ValueError("pipeline.pop_ae_checkpoint must be set when pipeline.train_pop_ae is false")
            logger.info("Loading pretrained PopAutoencoder checkpoint from %s", ckpt_path)
            pop_model = load_pop_autoencoder_checkpoint(
                ckpt_path=ckpt_path,
                gene_dim=gene_dim,
                model_cfg=cfg["model"],
                device=device,
            )

        sc_model: SingleCellAutoencoder | None = None
        if train_sc:
            sc_model = train_single_cell_baseline(
                cfg=cfg,
                handles=handles,
                output_dir=out_dir,
                device=device,
                logger=logger,
                log_dir=log_dir,
            )

        eval_dir = evaluate_saved_models(
            cfg=cfg,
            handles=handles,
            output_dir=out_dir,
            device=device,
            logger=logger,
            pop_model=pop_model,
            sc_model=sc_model,
        )
        logger.info("Experiment %s complete. Results saved in %s", exp_name, eval_dir)
    except Exception:
        logger.exception("Fatal error during experiment %s", exp_name)
        raise


if __name__ == "__main__":
    main()
