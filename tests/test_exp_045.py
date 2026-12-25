from src.cli.interval_population import evaluation_factory
from src.nn import population_sampler
from src.nn.fixed_population import experts
from src.utils.config import load_config


def test_fixed_split():
    cfg = load_config("configs/experiments/exp_045.yaml")
    assert cfg["study"]["targets"][-1] == 373 and cfg["study"]["reference"] == 2000
    assert cfg["encoding"]["marginal_sizes"] == [4]
    assert cfg["method"]["groups"] == 4 and cfg["method"]["arms"] == [
        "stratified",
        "iid",
    ]
    assert evaluation_factory(cfg["method"]) is population_sampler and callable(experts)
