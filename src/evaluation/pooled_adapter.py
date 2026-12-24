"""PopPert Appendix B.4 specifies 512 generated cells per condition."""

from src.evaluation import poppert


def evaluate(pop, predictions, dest, cfg, round_id):
    target = cfg["evaluation"]["target_cells"]
    if target != 512:
        raise ValueError("Expected 512 generated cells per PopPert test condition")
    if predictions is not None and not isinstance(predictions, dict):
        raise ValueError("Expected predictions indexed by condition")
    return poppert.evaluate(pop, predictions, dest, round_id, target_cells=target)


def summarize(results):
    expected = {1: "norman", 2: "adamson", 3: "replogle"}
    if set(results) != set(expected):
        raise ValueError("Expected three PopPert splits")
    merged = {}
    for split, (scores, _) in results.items():
        group = expected[split]
        if set(scores) != {group} or set(scores[group]) != set(poppert.METRICS):
            raise ValueError(f"Unexpected PopPert scores for split {split}")
        merged[group] = scores[group]
    return merged
