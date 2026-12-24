"""Registered settings for the paired Norman reconstruction runs."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.cli import reconstruction as job
from src.data.population_batches import PopulationBatches
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config


def test_registered_design():
    single, multi = [
        load_config(f"configs/experiments/exp_023{suffix}.yaml")
        for suffix in ("", "_mk_mmd")
    ]
    assert multi["variant"].pop("scdfm_mmd_scales") == [0.5, 1, 2, 4]
    assert multi["runtime"].pop("exp_name") == "exp_023/mk_mmd"
    assert single["runtime"].pop("exp_name") == "exp_023/mmd"
    assert multi == single
    assert single["benchmark"] == "perturbnet"
    data = single[single["benchmark"]]
    assert data["splits"] == [1, 2, 3, 4, 5]
    assert sum(data["test_conditions"]) == 546
    assert single["seeds"] == [17, 43, 89]
    assert (single["cells"], single["evaluation"]["rounds"]) == (128, 10)
    assert single["train"]["validation_batch_size"] == "all"
    assert single["train"]["validation_batches"] == 12
    original = load_config("configs/experiments/exp_019.yaml")
    assert single["model"] == original["model"]
    assert single["variant"] == original["variant"]
    assert single["train"] == {**original["train"], "validation_batch_size": "all"}
    assert data["n_vars"] == 2279 and data["n_de"] == 50
    src = Path(single["evaluation"]["table4_list"])
    assert checksum(src) == single["evaluation"]["table4_sha256"]
    assert [len(v) for v in json.loads(src.read_text()).values()] == [
        46,
        61,
        64,
        57,
        56,
    ]


def test_test_rows_and_official_subset_are_pinned(tmp_path):
    cfg = load_config("configs/experiments/exp_023.yaml")
    source = tmp_path / "list.json"
    source.write_text(json.dumps({"1": ["A/ctrl"]}))
    cfg["evaluation"].update(table4_list=str(source), table4_sha256=checksum(source))
    data = SimpleNamespace(
        x=np.zeros((200, 51)),
        train={"T/ctrl": np.arange(6)},
        valid={"V/ctrl": np.arange(6, 15)},
        test={"A/ctrl": np.arange(15, 150), "B/T": np.arange(150, 200)},
        fingerprint="test",
        table4={"A/ctrl"},
        eval_genes=np.tile(np.arange(50), (2, 1)),
    )
    pop = PopulationBatches(data, cfg, 1, data.train, data.valid)
    out = tmp_path / "out"
    job._plan(pop, cfg, out, "test")
    p = json.loads((out / "plan.json").read_text())
    assert p["table4"] == ["A/ctrl"] and p["reference_rows"]["A/ctrl"] == list(
        range(15, 150)
    )
    assert len(p["inputs"][0]["A/ctrl"]) == 128 and len(p["inputs"][0]["B/T"]) == 50
    data.table4 = {"B/T"}
    with pytest.raises(ValueError, match="subgroup"):
        job._plan(pop, cfg, out, "test")
