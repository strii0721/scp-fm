import csv
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA

from src.evaluation import poppert as scoring


@pytest.mark.parametrize(("n", "m"), [(7, 9), (128, 128), (128, 31), (17, 391)])
def test_emd_matches_scipy(n, m):
    rng = np.random.default_rng(104)
    x, y = (np.log1p(rng.poisson(1, (s, 302))) for s in (n, m))
    ref = np.mean([wasserstein_distance(a, b) for a, b in zip(x.T, y.T, strict=True)])
    assert scoring._emd(x, y) == pytest.approx(ref, abs=1e-13)


@pytest.mark.parametrize(("n", "m", "g"), [(12, 16, 35), (128, 69, 250), (2100, 7, 20)])
def test_energy_author_protocol(n, m, g):
    rng = np.random.default_rng(60)
    a, b = (rng.random((s, g)) for s in (n, m))
    if n > 2000:
        x = a[np.random.default_rng(42).choice(n, size=2000, replace=False)]
    else:
        x = a
    joined = np.vstack([x, b])
    z = PCA(
        n_components=min(100, min(joined.shape) - 1), random_state=42
    ).fit_transform(joined)
    p, q = z[: len(x)], z[len(x) :]
    assert scoring._energy(a, b) == pytest.approx(
        2 * cdist(p, q).mean() - pdist(p).mean() - pdist(q).mean(), abs=1e-12
    )


def test_real_input_signed_estimate():
    x = np.random.default_rng(90).random((27, 62))
    a = scoring._distances(x, x)
    assert a["emd"] == 0
    assert a["energy_distance"] == pytest.approx(-2 * pdist(x).mean() / len(x))
    assert all(v is None for v in scoring._distances(x[:4], x).values())


def test_evaluate(tmp_path, monkeypatch):
    x = np.random.default_rng(55).random((30, 52), dtype=np.float32)
    test = {"t1": np.arange(6), "t2": np.arange(6, 17)}
    data = NS(
        x=x,
        control=np.arange(17, 30),
        test=test,
        groups=dict.fromkeys(test, "norman"),
        genes=np.arange(52).astype(str),
    )
    pop = NS(data=data, inputs=[test], cells=128, evaluation_threads=1)

    def mock(pop, pred, real, control, threads):
        return {
            k: {
                metric: (None if k == "t1" and metric == "pr_auc" else 0.5)
                for metric in scoring.METRICS[:4] + scoring.METRICS[-2:]
            }
            for k in real
        }

    monkeypatch.setattr(scoring, "cell_scores", mock)
    a = scoring.evaluate(pop, None, tmp_path, 0)
    assert a["norman"]["emd"] == 0
    assert a["norman"]["energy_distance"] < 0
    assert a["norman"]["pr_auc"] == 0.5
    with (tmp_path / "results.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 2
    with pytest.raises(ValueError):
        scoring.evaluate(pop, np.zeros((2, 127, 52)), tmp_path, 0)
