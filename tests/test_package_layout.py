"""Interfaces that must survive source tree changes."""

import hashlib
import re
import subprocess
from importlib import import_module

from src import SOURCE_ROOT
from src.cli.pop_fm import pop_checkpoint
from src.preprocess.pop_fm.cache import digest
from src.utils.modules import load_component


def test_all_architectures_are_available_together():
    from src.nn.pop_fm import alpha, beta, gamma, delta
    from src.nn.scp_fm import SCPFMModel

    for package, model in (
        (alpha, alpha.PopAutoencoder),
        (beta, beta.PopulationV2),
        (alpha, alpha.FrozenPopulationMLP),
        (alpha, alpha.NormanPopulationMLP),
        (beta, beta.GroupedModel),
        (gamma, gamma.ProjectionModel),
        (gamma, gamma.PopFMBlocks),
        (gamma, gamma.ContinuousMoments),
        (gamma, gamma.MultiTagMoments),
        (gamma, gamma.GeometricMoments),
        (delta, delta.Allocation),
    ):
        assert model.__module__.startswith(package.__name__ + ".")
    assert SCPFMModel.__module__ == "src.nn.scp_fm.model"


def test_configured_components_and_archived_names():
    # Current YAML files must point to the actual implementation even without aliases.
    configs = (SOURCE_ROOT.parent / "configs").rglob("*.yaml")
    modules = {
        name for path in configs for name in re.findall(r"\bsrc\.[\w.]+", path.read_text())
    }
    assert modules
    for name in modules:
        assert load_component(name) is import_module(name)
    for old, current in (
        ("src.nn.whole_blocks", "src.nn.pop_fm.gamma.whole_blocks"),
        ("src.nn.population_sampler", "src.nn.pop_fm.beta.grouped.population_sampler"),
        ("src.data.interval_holdout", "src.data.pop_fm.interval_holdout"),
        ("src.evaluation.block_retrieval", "src.evaluation.pop_fm.gamma.block_retrieval"),
    ):
        assert load_component(old) is import_module(current)


def test_flat_source_name_is_part_of_archived_training_hash(monkeypatch):
    revision = "b" * 40
    old = "nn/pop_encoder.py"
    new = "nn/pop_fm/alpha/pop_encoder.py"
    blob = b"old encoder"
    calls = []

    def git_show(cmd, cwd, **kwargs):
        assert cwd == SOURCE_ROOT.parent
        calls.append(cmd[-1])
        if cmd[-1] == f"{revision}:src/{new}":
            raise subprocess.CalledProcessError(128, cmd)
        assert cmd[-1] == f"{revision}:src/{old}"
        return blob

    monkeypatch.setattr(pop_checkpoint.subprocess, "check_output", git_show)
    try:
        expected = digest({old: hashlib.sha256(blob).hexdigest()})
        assert pop_checkpoint._recorded_code(revision, (new,)) == expected
        assert calls == [f"{revision}:src/{p}" for p in (new, old)]
    finally:
        pop_checkpoint._recorded_code.cache_clear()


def test_before_and_after_the_renumbering():
    prefix = "src.nn.pop_fm."
    for previous, current in (
        ("gamma.variant_019", "alpha.mlp.variant_019"),
        ("delta.population_sampler", "beta.grouped.population_sampler"),
        ("delta.popfm_delta", "beta.grouped.model"),
        ("epsilon.popfm_epsilon", "gamma.projection"),
        ("epsilon.restore_blocks", "gamma.restore_blocks"),
        ("eta", "gamma.multitag"),
        ("theta.scaling", "gamma.geometry.scaling"),
        ("kappa", "delta"),
        ("omicron", "delta.residual"),
        ("omega.independent", "beta.compact.independent"),
    ):
        assert load_component(prefix + previous) is import_module(prefix + current)
    for name in ("alpha", "beta", "gamma", "delta", "gamma.geometry", "delta.residual"):
        assert load_component(prefix + name) is import_module(prefix + name)
    assert load_component("src.evaluation.pop_fm.epsilon.block_retrieval") is import_module(
        "src.evaluation.pop_fm.gamma.block_retrieval"
    )
