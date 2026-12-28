"""Two entry points for formal Pop-FM evaluation."""

from src.evaluation.pop_fm.pop_fm_eval import ReconstructionEvaluator
from src.evaluation.pop_fm.pop_latent import LatentEvaluator

__all__ = ["LatentEvaluator", "ReconstructionEvaluator", "pop_evaluator"]


def pop_evaluator(cfg):
    """Create the evaluator for both run scoring and report generation."""
    task = cfg["evaluation"]["task"]
    if task == "latent":
        return LatentEvaluator(cfg)
    if task in ("reconstruction", "comparison"):
        return ReconstructionEvaluator(cfg)
    raise ValueError(f"Unknown Pop-FM task: {task}")
