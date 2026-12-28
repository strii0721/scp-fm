from src.cli.pop_fm.distribution.interval_population import evaluation_factory
from src.utils.config import load_config


def test_full_condition_preset():
    cfg = load_config("configs/experiments/exp_066.yaml")
    width = cfg["method"]["width"]
    assert width == 433
    assert cfg["study"]["targets"][-1] == 373
    assert cfg["study"].get("split", cfg["method"].get("split")) == 3
    assert cfg["method"]["depth"] == 16 and cfg["method"]["block"] == 2
    assert cfg["encoding"]["context_budget"] == (width + 1) * (width + 2) // 2
    assert cfg["method"]["arms"] == ["full_iid", "full_fixed"]
    assert evaluation_factory(cfg["method"]).__name__ == "src.nn.pop_fm.epsilon.whole_blocks"
    assert cfg["seeds"] == [17, 43, 89] and cfg["evaluation"]["rounds"] == 10
