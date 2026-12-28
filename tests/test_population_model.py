import numpy as np
import pytest

from src.cli.scp_fm.population import main
from src.nn.scp_fm import population_model as api


def data():
    rng = np.random.default_rng(1)
    g = 768
    genes = np.array([f"g{i}" for i in range(g)])
    x = rng.poisson(np.exp(rng.normal(size=(896, 1)) * 0.4 + rng.normal(size=(1, g))))
    return dict(
        control=x[:256],
        perturbed=x[256:],
        targets=np.arange(20),
        sizes=np.full(20, 32),
        genes=genes,
    )


def test_cli(tmp_path):
    train = data()
    x = train["control"][:128]
    genes = train["genes"]
    np.savez(tmp_path / "train.npz", **train)
    np.savez(tmp_path / "control.npz", counts=x, genes=genes)
    folder = tmp_path / "model"

    def cmd(task, source, dest=None, extra=()):
        args = [
            task,
            "--input",
            str(tmp_path / (source + ".npz")),
            "--model",
            str(folder),
        ]
        if dest:
            args += ["--output", str(tmp_path / (dest + ".npz"))]
        main([*args, *extra])
        if dest:
            with np.load(tmp_path / (dest + ".npz")) as f:
                return dict(f)

    cmd("fit", "train", extra=["--budget", "320", "--controls", "16", "--draws", "3"])
    m, identifier = api.load_bundle(folder)
    assert m.width == 1078
    z = cmd("encode", "control", "state")
    assert set(z) == {"z", "model_id"} and z["model_id"] == identifier
    flags = ["--target", "g24"]
    end = cmd("transport", "state", "endpoint", flags)
    a = cmd("decode", "endpoint", "decoded")
    b = cmd("predict", "control", "predicted", flags)
    y, u, v = api.predict(m, x, genes, "g24")
    np.testing.assert_array_equal(y, a["counts"])
    np.testing.assert_array_equal(y, b["counts"])
    np.testing.assert_array_equal(genes, b["genes"])
    np.testing.assert_array_equal(z["z"], u)
    np.testing.assert_array_equal(end["z"], v)
    assert y.dtype.kind in "iu" and y.min() >= 0 and y.sum(1).min() > 0
    with pytest.raises(FileExistsError):
        cmd("encode", "control", "state")
    np.savez(tmp_path / "bad.npz", z=z["z"], model_id="other")
    with pytest.raises(ValueError):
        cmd("decode", "bad", "fail")
    with pytest.raises(ValueError):
        api.encode(m, x, genes[::-1])
    with pytest.raises(ValueError):
        api.encode(m, x * 0, genes)
    with pytest.raises(ValueError):
        api.encode(m, -x, genes)
    with pytest.raises(ValueError):
        api.transport(m, u, "not-in-model")
    with pytest.raises(ValueError):
        api.decode(m, np.full_like(v, np.nan))
    with pytest.raises(ValueError):
        api.decode(m, v[:-1])
    with pytest.raises(ValueError):
        api.predict(m, x[:110], genes, "g18")
    with (folder / "codec.npz").open("ab") as f:
        f.write(b"!")
    with pytest.raises(ValueError):
        api.load_bundle(folder)


def test_budget():
    train = data()
    with pytest.raises(ValueError):
        api.fit(**train, budget=13)
    with pytest.raises(ValueError):
        api.fit_family(**train, budgets=(64, 64))
