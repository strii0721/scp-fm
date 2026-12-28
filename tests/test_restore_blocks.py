import numpy as np
import pytest
import torch

from src.nn.pop_fm.epsilon.block_population import fit_dictionary
from src.nn.pop_fm.epsilon.restore_blocks import PopFMBlocks
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


def test_checkpoint_pair_and_empirical_sampling(tmp_path):
    r = np.random.default_rng(513)
    p = tmp_path
    genes = np.arange(24).astype("U")
    x = r.random((60, 24), dtype="f4")
    x[x < 0.5] = 0
    np.savez(
        p / "projection.npz",
        genes=genes,
        location=x.mean(0),
        loadings=np.linalg.qr(r.standard_normal((24, 9)))[0],
        variance=np.ones(9),
    )
    meta = {"checksum": checksum(p / "projection.npz")}
    atomic_json_save(meta, p / "projection.json")
    np.savez(
        p / "dictionary.npz",
        genes=genes,
        selected=np.arange(60),
        **fit_dictionary(x.reshape(-1, 2), 9),
    )
    atomic_json_save({"width": 9, "block": 2, "depth": 9}, p / "dictionary.json")
    atomic_json_save({"fit": meta, "code_f32": 340}, p / "diagnostic.json")
    atomic_json_save(
        {
            "scores": {
                k: checksum(p / k)
                for k in ("dictionary.npz", "dictionary.json", "diagnostic.json")
            }
        },
        p / "done.json",
    )
    m = PopFMBlocks(p, p)
    # Exercise both loaders without duplicating the test checkpoint.
    for model in ("exp_052", "exp_058", "exp_048/shared"):
        (p / model).mkdir(parents=True)
        (p / model / "line").symlink_to(p, target_is_directory=True)
    assert PopFMBlocks.from_outputs(p, "line")._id == m._id
    assert PopFMBlocks.from_outputs(p, "line", dictionary="exp_058")._id == m._id
    with pytest.raises(ValueError):
        PopFMBlocks.from_outputs(p, "line", dictionary="unknown")
    c = m.encode(x[:9], genes=genes)
    y = m.reconstruct(c, support_size=9)
    z = m.decode(c, support_size=9, cells=32, seed=18)
    torch.testing.assert_close(z, y[rng_indices(9, 32)])
    with pytest.raises(ValueError):
        m.encode(x, genes=genes)
    with pytest.raises(ValueError):
        m.encode(x[:9], genes=genes[::-1])
    with pytest.raises(ValueError):
        m.reconstruct(c._replace(model_id=("", "")), support_size=9)
    (p / "dictionary.json").write_text("{}")
    with pytest.raises(ValueError):
        PopFMBlocks(p, p)


def rng_indices(n, k):
    return np.random.default_rng(18).integers(n, size=k)


def test_load_variable_inputs_and_odd_genes(tmp_path):
    r = np.random.default_rng(81)
    root = tmp_path / "shared"
    root.mkdir()
    x = r.random((100, 21), dtype="f4")
    x[x < 0.5] = 0
    genes = np.arange(21).astype("U")
    np.savez(
        root / "basis.npz",
        location=x.mean(0),
        loadings=np.linalg.qr(r.normal(size=(21, 12)))[0],
        variance=np.ones(12),
        genes=genes,
    )
    np.savez(
        root / "blocks.npz",
        genes=genes,
        **fit_dictionary(np.pad(x, ((0, 0), (0, 1))).reshape(-1, 2), 10),
    )
    atomic_json_save(
        {
            "hash": checksum(root / "blocks.npz"),
            "basis": checksum(root / "basis.npz"),
            "width": 12,
            "depth": 10,
            "block": 2,
        },
        root / "blocks.json",
    )
    m = PopFMBlocks.from_condition(tmp_path)
    assert m.capacity == 12
    for n in (5, 9, 12):
        c = m.encode(x[:n], genes=genes)
        assert m.decode(c, support_size=n, cells=42, seed=12).shape == (42, 21)
