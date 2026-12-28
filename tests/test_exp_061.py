from src.utils.config import load_config


def test_fixed_dictionary_and_archived_retrieval():
    cfg = load_config("configs/experiments/exp_061.yaml")
    old = load_config("configs/experiments/exp_054.yaml")
    assert cfg["audit"]["dictionary"] == "outputs/exp_058"
    assert old["audit"]["dictionary"] == "outputs/exp_052"
    assert cfg["audit"] == {**old["audit"], "dictionary": "outputs/exp_058"}
    assert cfg["dataset"] == old["dataset"]
    assert cfg["evaluation"] == old["evaluation"]
