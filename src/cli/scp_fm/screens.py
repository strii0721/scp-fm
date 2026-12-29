"""Index only the requested split of a screen. No implicit expression access."""

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist

from src.cli.pop_fm import h1, kolf
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.scp_fm.fit_local import pca, pool_rows


class Selected:
    """A row view without materializing a multi-GB fancy index."""

    def __init__(self, data, rows):
        self._data = data
        self.rows = rows
        self.shape = (len(rows), data.shape[1])
        self.dtype = data.dtype

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, ix):
        return self._data[self.rows[ix]]


def partition(panel, role, reference=False):
    if role not in kolf.roles:
        raise ValueError("unknown split")
    if panel == "H1":
        genes = np.load(h1.out / "features.npz")["genes"]
        groups = h1.groups(role)
        names = list(groups)
        lut = {g: i for i, g in enumerate(genes)}
        idx = np.asarray([lut[t] for t in names])
        sizes = np.asarray([len(a) for a in groups.values()])
        bg = Selected(h1.load("train"), np.load(h1.out / "controls.npz")[role])
        cells = (
            Selected(h1.load(role), np.concatenate(list(groups.values())))
            if reference
            else None
        )
    elif panel in kolf.panels:
        p = kolf.out / panel
        genes = np.load(p / "panel.npz")["genes"]
        u = np.load(p / (role + ".npz"))
        first = sum(
            len(np.load(p / (r + ".npz"))["ntc"])
            for r in kolf.roles[: kolf.roles.index(role)]
        )
        bg = kolf.load(panel, "controls")[first : first + len(u["ntc"])]
        names, idx, sizes = u["targets"], u["indices"], u["sizes"]
        cells = kolf.load(panel, role) if reference else None
    else:
        raise ValueError("unknown panel")
    np.testing.assert_array_equal(genes[idx], names)
    if reference and sizes.sum() != len(cells):
        raise ValueError("mismatched cell order")
    return bg, cells, idx, sizes, genes


def evaluation_axes(bg, cells, e, seed):
    mean, v = pca(pool_rows(bg, cells, e), 50, seed + 2)
    directions = np.random.default_rng(seed + 3).normal(size=(50, 256))
    directions /= np.linalg.norm(directions, axis=0)
    m, m2 = np.zeros((2, len(mean)))
    points = []
    for j in range(0, len(bg), 512):
        x = expression(pad(bg[j : j + 512]))
        m += x.sum(0, dtype=float)
        m2 += (x * x).sum(0, dtype=float)
        points.append((x - mean) @ v[:, :10])
    points = np.vstack(points)
    selected = np.argsort(-(m2 / len(bg) - (m / len(bg)) ** 2))[:200]
    centers, _ = kmeans2(points, 8, iter=25, minit="++", seed=seed + 4)
    limit = np.quantile(cdist(points, centers).min(1), 0.95)
    return higher(
        dict(
            mean=mean,
            components=v.T.copy(),
            directions=directions,
            selected=selected,
            centers=centers,
            limit=limit,
        ),
        points,
    )


def higher(s, points):
    mu = points.mean(0, dtype=float)
    sd = points.std(0, dtype=float).clip(1.0e-6)
    local, _ = kmeans2((points - mu) / sd, 11, iter=30, minit="++", seed=13201)
    return dict(s, loc_mu=mu, loc_sd=sd, loc_centers=local)
