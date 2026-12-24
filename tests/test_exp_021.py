"""Registered settings for the paired Norman reconstruction runs."""

from src.utils.config import load_config


def test_registered_design():
    single, multi = [
        load_config(f"configs/experiments/exp_021{suffix}.yaml")
        for suffix in ("", "_mk_mmd")
    ]
    assert multi["variant"].pop("scdfm_mmd_scales") == [0.5, 1, 2, 4]
    assert multi["runtime"].pop("exp_name") == "exp_021/mk_mmd"
    assert single["runtime"].pop("exp_name") == "exp_021/mmd"
    assert multi == single
    assert single["benchmark"] == "biolord"
    data = single[single["benchmark"]]
    assert data["splits"] == [1, 2, 3, 4, 5]
    assert sum(data["test_conditions"]) == 376
    assert single["seeds"] == [17, 43, 89]
    assert (single["cells"], single["evaluation"]["rounds"]) == (128, 10)
    assert single["train"]["validation_batch_size"] == "all"
    assert single["train"]["validation_batches"] == 12
    original = load_config("configs/experiments/exp_019.yaml")
    assert single["model"] == original["model"]
    assert single["variant"] == original["variant"]
    assert single["train"] == {**original["train"], "validation_batch_size": "all"}
    refs = single["evaluation"]["no_perturb_mse"]
    assert sorted(refs) == data["splits"]
    assert all(set(refs[s]) == {"D0", "D1", "D2"} for s in refs)
    assert len({v for row in refs.values() for v in row.values()}) == 15
