from src.cli.pop_fm.distribution.interval_population import evaluation_factory
from src.utils.config import load_config


def test_population_dimensions():
    cfg = load_config("configs/experiments/exp_057.yaml")
    w = cfg["method"]["width"]
    assert w == 433
    assert cfg["encoding"]["context_budget"] == (w + 1) * (w + 2) // 2
    assert cfg["study"]["targets"][-1] == 373
    assert cfg["method"]["arms"] == ["full_iid", "full_fixed", "limited_iid"]
    assert evaluation_factory(cfg["method"]).__name__ == "src.nn.pop_fm.epsilon.whole_blocks"
