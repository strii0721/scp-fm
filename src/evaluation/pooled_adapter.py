"""Score CellFlow's full per-condition prediction count with the original metrics."""

from src.evaluation import cellflow


def evaluate(pop, predictions, dest, cfg, round_id):
    if predictions is None:
        return cellflow.evaluate(pop, None, dest, round_id)
    if not isinstance(predictions, dict):
        raise TypeError("Expected one prediction matrix per condition")
    return cellflow.evaluate(
        pop,
        predictions,
        dest,
        round_id,
        target_cells=cfg["evaluation"]["target_cells"],
    )


def summarize(results):
    """Pool individual conditions before taking the median within each group."""
    paths = (folder / "results.csv" for _, folder in results.values())
    return cellflow.pooled_scores(paths)
