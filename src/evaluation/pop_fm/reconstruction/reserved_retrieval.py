"""Apply the established retrieval test to eligible reserved targets only."""

from src.data.pop_fm.reserved_conditions import report_config, samples
from src.evaluation.pop_fm.epsilon import block_retrieval


def evaluate(cfg, data, models, li, home, device):
    line, path = samples(cfg, li, data, home, pairs=True)
    scores = block_retrieval.evaluate(cfg, line, models, li, home, device)
    return [path, *scores]


def report(cfg, names, home, tau):
    return block_retrieval.report(report_config(cfg, pairs=True), names, home, tau)
