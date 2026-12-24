"""Compare biolord means using the observed cell count per test condition."""

import numpy as np

from src.evaluation import adamson as benchmark


def evaluate(pop, predictions, dest, cfg, round_id):
    spec = cfg["evaluation"]
    if predictions is not None and (
        not isinstance(predictions, dict) or spec["target_cells"] != "observed"
    ):
        raise ValueError("Expected predictions by condition at observed cell counts")
    reference = spec["no_perturb_mse"][pop.split]
    return benchmark.evaluate(pop, predictions, dest, reference, round_id)


def summarize(results):
    """Each split contributes one normalized score per metric."""
    if not results or any(
        set(scores) != set(benchmark.METRICS)
        or any(not np.isfinite(v) for v in scores.values())
        for scores, _ in results.values()
    ):
        raise ValueError("Missing or invalid split scores")
    return {
        key: float(np.mean([scores[key] for scores, _ in results.values()]))
        for key in benchmark.METRICS
    }
