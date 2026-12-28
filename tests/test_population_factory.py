from src.cli.pop_fm.distribution.interval_population import evaluation_factory
from src.nn.pop_fm.delta import adjusted_population, grouped_population


def test_prepared_population_exposes_its_factory_and_fitted_checkpoint():
    direct = {"module": "src.nn.pop_fm.delta.adjusted_population"}
    assert evaluation_factory(direct) is adjusted_population
    method = {**direct, "prepare_module": "src.nn.pop_fm.delta.grouped_population"}
    md = evaluation_factory(method)
    assert md is grouped_population and callable(md.checkpoint)
