"""End-to-end EXP_001 runner: train PopAutoencoder + SingleCellAE, then run Exp 1 & Exp 2."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.cli.eval_pop_fm import evaluate_saved_models
from src.cli.train_pop_ae import resolve_device, train_models
from src.data.pop_dataset import load_dataset_handles
from src.utils.config import load_config, save_effective_config
from src.utils.logging import setup_logger
from src.utils.seed import set_seed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run EXP_001 Pop-FM joint validation pipeline.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    args, unknown = parser.parse_known_args(argv)

    cfg = load_config(args.config, overrides=unknown)
    set_seed(int(cfg.get("seed", 42)))

    out_dir = Path(cfg["runtime"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("scp_fm.exp001", log_file=out_dir / "exp_001.log")
    save_effective_config(cfg, out_dir / "effective_config.yaml")

    handles = load_dataset_handles(cfg["data"]["processed_root"], cfg["data"]["datasets"])
    device = resolve_device(cfg)
    pop_model, sc_model = train_models(
        cfg=cfg,
        handles=handles,
        output_dir=out_dir,
        device=device,
        logger=logger,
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
    logger.info("EXP_001 complete. Results saved in %s", eval_dir)


if __name__ == "__main__":
    main()
