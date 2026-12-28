import numpy as np
import pytest
import torch

from src.nn.pop_fm.epsilon.restore_blocks import PopFMBlocks
from src.utils.config import load_config


def toy():
    g = np.random.default_rng(302)
    x = g.random((75, 29), dtype="f4")
    x[x < 0.55] = 0
    y = np.arange(len(x)) % 5
    names = [f"g_{i}" for i in range(x.shape[1])]
    cfg = load_config("configs/base/pop_fm_epsilon.yaml")
    cfg.update(capacity=15, fit_block=11, depth=9)
    return x, names, y, cfg


def test_export_and_sampling(tmp_path):
    x, names, labels, cfg = toy()
    m = PopFMBlocks.fit(x, conditions=labels, genes=names, config=cfg)
    code = m.encode(x[:14], genes=names)
    assert m.code_bytes == code.moments.bytes_used()
    population = m.decode(code, support_size=14, cells=37, seed=22)
    path = m.save(tmp_path / "test.npz")
    with pytest.raises(FileExistsError):
        m.save(path)
    with np.load(path, allow_pickle=False) as f:
        assert len(f["genes"]) == 29
        assert f["loadings"].shape == (29, 15)
        assert set(f.files) == {
            "schema",
            "signature",
            "model_id",
            "genes",
            "location",
            "variance",
            "loadings",
            "centers",
            "axis",
            "threshold",
        }
        values = dict(f)
    copy = PopFMBlocks.load(path)
    again = copy.encode(x[:14], genes=names)
    for a, b in zip(code.moments, again.moments, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(
        population, copy.decode(code, support_size=14, cells=37, seed=22)
    )
    assert copy.capacity == 15
    assert len(copy.genes) == 29
    values["threshold"][1] += 0.5
    np.savez(tmp_path / "edited.npz", **values)
    with pytest.raises(ValueError, match="Changed"):
        PopFMBlocks.load(tmp_path / "edited.npz")


def test_fit_recovers_training_projection_and_dictionary():
    from src.nn.pop_fm.epsilon.block_population import fit_dictionary
    from src.nn.pop_fm.shared.projection import training_components

    x, names, labels, cfg = toy()
    m = PopFMBlocks.fit(x, conditions=labels, genes=names, config=cfg)
    ids = [np.flatnonzero(labels == target) for target in np.unique(labels)]
    pc, _ = training_components(
        x[np.concatenate(ids)],
        ids,
        (m.capacity + 1) * (m.capacity + 2) // 2,
        "cpu",
        cfg["fit_block"],
    )
    np.testing.assert_array_equal(m._net.v.numpy(), pc["loadings"])
    r = np.random.default_rng(cfg["seed"])
    sub = x[[r.choice(i) for i in ids]]
    pairs = np.pad(sub, ((0, 0), (0, 1))).reshape(-1, 2)
    np.testing.assert_array_equal(
        m._net.tree.centers.numpy(), fit_dictionary(pairs, cfg["depth"])["centers"]
    )


def test_invalid_training():
    x, names, labels, cfg = toy()
    for g, y, c in [
        (names[:-1], labels, cfg),
        ([names[0]] * 29, labels, cfg),
        (names, labels[1:], cfg),
        (names, np.arange(75), cfg),
        (names, labels, {**cfg, "capacity": 32}),
    ]:
        with pytest.raises(ValueError):
            PopFMBlocks.fit(x, conditions=y, genes=g, config=c)
    x[0, 0] = np.inf
    with pytest.raises(ValueError):
        PopFMBlocks.fit(x, conditions=labels, genes=names, config=cfg)


def test_precision_changes_only_cross_storage_and_keeps_original_size():
    x, names, labels, cfg = toy()
    model = PopFMBlocks.fit(x, conditions=labels, genes=names, config=cfg)
    a = model.encode(x[:12], genes=names)
    b = model.encode(x[:12], genes=names, cross_bits=64)
    assert a.cells == b.cells == 12
    assert torch.equal(a.moments.gram, b.moments.gram)
    assert torch.equal(a.moments.weighted, b.moments.weighted)
    assert torch.equal(a.moments.cross, b.moments.cross.float())
    assert model.code_bytes == a.moments.bytes_used()
    assert (
        b.moments.bytes_used() == a.moments.bytes_used() + 4 * a.moments.cross.numel()
    )
    assert model.decode(b, cells=39, seed=12).shape == (39, 29)
    torch.testing.assert_close(
        model.reconstruct(a), model.reconstruct(a, support_size=12)
    )
    with pytest.raises(ValueError, match="input count"):
        model.decode(b, support_size=13, cells=39, seed=12)
    with pytest.raises(ValueError, match="moment dimensions"):
        model.reconstruct(
            a._replace(moments=a.moments._replace(cross=a.moments.cross.T))
        )
    with pytest.raises(ValueError, match="precision"):
        model.encode(x[:11], genes=names, cross_bits=16)
