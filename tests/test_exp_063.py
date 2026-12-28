from src.utils.config import load_config


def test_retrieval_protocol_is_unchanged():
    cfg = load_config("configs/experiments/exp_063.yaml")
    prev = load_config("configs/experiments/exp_061.yaml")
    assert cfg["audit"] == {
        **prev["audit"],
        "module": "src.evaluation.pop_fm.reconstruction.reserved_retrieval",
    }
    assert cfg["dataset"] == prev["dataset"]
    assert cfg["reserved"]["conditions"] == [39, 51, 97] and cfg["reserved"][
        "paired"
    ] == [5, 4, 18]
    assert cfg["evaluation"] == prev["evaluation"]
