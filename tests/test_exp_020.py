"""Registered settings for the paired Norman reconstruction runs."""

from src.utils.config import load_config


def test_registered_design():
    single, multi = [
        load_config(f"configs/experiments/exp_020{suffix}.yaml")
        for suffix in ("", "_mk_mmd")
    ]
    assert multi["variant"].pop("scdfm_mmd_scales") == [0.5, 1, 2, 4]
    assert multi["runtime"].pop("exp_name") == "exp_020/mk_mmd"
    assert single["runtime"].pop("exp_name") == "exp_020/mmd"
    assert multi == single
    assert single["benchmark"] == "cellflow"
    data = single[single["benchmark"]]
    assert data["splits"] == [1, 2, 3, 4, 5]
    assert sum(data["test_conditions"]) == 561
    assert single["seeds"] == [17, 43, 89]
    assert (single["cells"], single["evaluation"]["rounds"]) == (128, 10)
    assert single["train"]["validation_batch_size"] == "all"
    assert single["train"]["validation_batches"] == 12
    original = load_config("configs/experiments/exp_019.yaml")
    assert single["model"] == original["model"]
    assert single["variant"] == original["variant"]
    assert single["train"] == {**original["train"], "validation_batch_size": "all"}
    assert data["control_seed"] == 2024 and data["heldout_controls"] == 500
    assert all(sum(d) == data["n_obs"] + 500 for d in data["cellflow_sizes"])
