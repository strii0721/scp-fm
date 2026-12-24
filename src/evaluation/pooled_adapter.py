"""Score PerturbNet at each reference population size, using Table 4 eligibility."""

from src.evaluation import perturbnet


def evaluate(pop, predictions, dest, cfg, round_id):
    # The dataset loader already capped each reference at 1,000 cells.
    if predictions is not None and (
        not isinstance(predictions, dict)
        or cfg["evaluation"]["target_cells"] != "observed"
    ):
        raise ValueError("Expected predictions by condition at observed cell counts")
    return perturbnet.evaluate(pop, predictions, dest, round_id)


def summarize(results):
    """Pool eligible (split, condition) pairs before taking medians and means."""
    paths = (folder / "results.csv" for _, folder in results.values())
    return perturbnet.pooled_scores(paths, table4_only=True)
