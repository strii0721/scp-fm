"""Keep scBIG evaluation groups separate after matching each condition's size."""

from src.evaluation import scbig


def evaluate(pop, predictions, dest, cfg, round_id):
    if cfg["evaluation"]["target_cells"] != "observed":
        raise ValueError("Expected per-condition observed sizes for scBIG")
    if predictions is not None and not isinstance(predictions, dict):
        raise ValueError("Expected predictions indexed by condition")
    return scbig.evaluate(pop, predictions, dest, round_id)


def summarize(results):
    expected = {1: {"additive"}, 2: {"single", "double"}, 3: {"rpe1"}}
    if set(results) != set(expected):
        raise ValueError("Expected three scBIG splits")
    merged = {}
    for split, (scores, _) in results.items():
        if set(scores) != expected[split] or any(
            set(row) != set(scbig.METRICS) for row in scores.values()
        ):
            raise ValueError(f"Unexpected scBIG scores for split {split}")
        merged.update(scores)
    return merged
