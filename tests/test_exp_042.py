import pytest

from src.cli.pop_fm.distribution.interval_population import evaluation_factory
from src.nn.pop_fm.beta.grouped import fixed_population, population_sampler
from src.utils.config import load_config


def test_paired_inference_arms():
    cfg = load_config("configs/experiments/exp_042.yaml")
    spec = cfg["method"]
    assert spec["arms"] == ["stratified", "iid"]
    assert evaluation_factory(spec) is population_sampler
    assert spec["groups"] == 4
    with pytest.raises(ValueError):
        fixed_population.experts(cfg, {}, {}, "other", "cpu", None)
