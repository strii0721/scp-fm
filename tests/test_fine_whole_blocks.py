def test_two_gene_config_uses_training_split():
    from src.utils.config import load_config

    cfg = load_config("configs/base/fine_whole_blocks.yaml")
    spec = cfg["method"]
    assert (spec["block"], spec["depth"]) == (2, 16)
    assert spec["arms"] == ["full_iid", "full_fixed"]
    assert spec["module"] == spec["prepare_module"] == "src.nn.pop_fm.epsilon.whole_blocks"
