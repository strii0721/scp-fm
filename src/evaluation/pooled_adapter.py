"""Evaluate only the pooled prediction matched to each HepG2 test count."""

import numpy as np

from src.evaluation import perturbdiff


def evaluate(pop, predictions, dest, cfg, round_id):
    settings = cfg["evaluation"]
    if settings["target_cells"] != "observed":
        raise ValueError("PerturbDiff requires the observed size per condition")
    test = pop.data.test
    if predictions is not None and (
        not isinstance(predictions, dict)
        or predictions.keys() != test.keys()
        or any(
            not isinstance(x, np.ndarray)
            or x.shape != (len(test[key]), pop.data.x.shape[1])
            for key, x in predictions.items()
        )
    ):
        raise ValueError("Expected one matched PerturbDiff matrix per condition")
    return perturbdiff.evaluate(pop, predictions, dest, round_id, settings["threads"])


def summarize(results):
    if set(results) != {1}:
        raise ValueError("Expected a single HepG2 split")
    scores, _ = results[1]
    if set(scores) != set(perturbdiff.METRICS):
        raise ValueError("Incomplete PerturbDiff scores")
    return scores
