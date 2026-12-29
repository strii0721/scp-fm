from src.cli.pop_fm.distribution.interval_population import evaluation_factory
from src.nn.pop_fm.beta.grouped import adjusted_population, grouped_population


def test_prepared_population_exposes_its_factory_and_fitted_checkpoint():
    direct = {"module": "src.nn.pop_fm.beta.grouped.adjusted_population"}
    assert evaluation_factory(direct) is adjusted_population
    method = {**direct, "prepare_module": "src.nn.pop_fm.beta.grouped.grouped_population"}
    md = evaluation_factory(method)
    assert md is grouped_population and callable(md.checkpoint)
