import numpy as np
import pytest

from src.cli.pop_fm.data.pop_shared import publish, validate
from src.data.pop_fm.pop_shared import (
    SharedDraws,
    draw_settings,
    random_batch,
    write_line,
)
from src.utils.config import load_config


def tiny():
    cfg = load_config("configs/preprocess/pop_fm_shared.yaml")
    cfg["cells"] = 4
    cfg["preprocess"]["expected_genes"] = 7
    cfg["evaluation"]["reconstruction_rounds"] = 2
    cfg["shared"]["replicates"] = 16
    return draw_settings(cfg, "test")


def test_draws_roundtrip(tmp_path):
    spec = tiny()
    source = np.arange(32).reshape(2, 4, 4)
    stage = tmp_path / "stage"
    stage.mkdir()
    names = write_line(stage / "A", {"z": source, "a": source + 32}, spec, 1)
    folder = tmp_path / "published"
    publish(stage, folder, {**spec, "conditions": {"A": names}})
    manifest = validate(folder, spec)
    data = SharedDraws.load(folder, manifest, "A")
    assert data.conditions == ("a", "z")
    ids, positions, noise = data.batch("z", 1, 43)
    np.testing.assert_array_equal(ids, source[0, 1])
    p, z = random_batch(spec, 1, 1, 1, 43)
    np.testing.assert_array_equal(positions, p)
    np.testing.assert_array_equal(noise, z)
    assert not noise.flags.writeable and noise.dtype == np.float32
    assert noise.shape == (4, 7) and positions.shape == (16, 4)
    assert len(np.unique(ids[positions[0]])) < 4
    for key in [("a", 1, 43), ("z", 0, 43), ("z", 1, 89)]:
        _, other, variant = data.batch(*key)
        assert not np.array_equal(positions, other)
        assert not np.array_equal(noise, variant)
    with pytest.raises(IndexError):
        data.batch("z", -1, 43)
    with pytest.raises(ValueError, match="Incompatible"):
        validate(folder, {**spec, "dataset_id": "new"})
    (folder / "A" / "noise.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        validate(folder, spec)


def test_streams_and_replicates():
    spec = tiny()
    p, noise = random_batch(spec, 0, 0, 0, 17)
    more, second = random_batch({**spec, "replicates": 32}, 0, 0, 0, 17)
    np.testing.assert_array_equal(p, more[:16])
    np.testing.assert_array_equal(noise, second)
    assert p.dtype == np.uint8 and p.min() == 0 and p.max() == 3
