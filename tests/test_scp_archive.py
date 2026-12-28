from src.utils.config import load_config
from src.utils.scp_archive import relocated, reference_path


def test_norman_paths_preserve_original_identity():
    cfg = load_config("configs/experiments/scp_fm/exp_001.yaml")
    assert cfg["runtime"]["exp_name"] == "exp_001"
    old = {
        **cfg,
        "runtime": dict(
            cfg["runtime"],
            exp_name="exp_079",
            output_root="outputs",
            log_root="logs",
            reference="resources/exp_079_norman.json",
        ),
    }
    assert relocated(old) == cfg and reference_path(old).is_file()
    assert old["runtime"]["output_root"] == "outputs"
    assert relocated({**old, "seeds": [99]}) != cfg
