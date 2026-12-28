"""Measure reconstruction for all reserved targets with at least 128 cells."""

from src.data.pop_fm.reserved_conditions import report_config, samples
from src.evaluation.pop_fm.reconstruction import fixed_resampling


def evaluate(cfg, data, models, li, home, device):
    measured, path = samples(cfg, li, data, home, pairs=False)
    ref = fixed_resampling.new_reference(cfg, measured.inputs.input_ids, li)
    result = fixed_resampling.score_selected(cfg, measured, li, home, device, ref)
    return [path, *result]


def report(cfg, names, home, tau):
    return fixed_resampling.report(report_config(cfg, pairs=False), names, home, tau)
