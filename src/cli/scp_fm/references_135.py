"""Use only training controls to describe genes across four backgrounds."""

import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from src.cli.pop_fm.h1 import load, meta
from src.cli.pop_fm.h1 import out as prep
from src.data.pop_fm.pop_partitions import PopulationData
from src.nn.pop_fm.beta.local import local
from src.nn.pop_fm.beta.local.mixed import DepthLocal
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.scp_fm.phi import Phi
from src.preprocess.pop_fm.cache import read_manifest
from src.preprocess.pop_fm.pop_fm_preprocess import (
    _read_categorical_or_str,
    read_var_gene_metadata,
)

out = prep.parent / "exp_135"


def aligned(genes, names):
    seen = Counter(names)
    lookup = {k: i for i, k in enumerate(names) if seen[k] == 1}
    return np.array([lookup.get(k, -1) for k in genes])


def references(genes):
    root = Path("/sketch/chenjiahe26/pop-fm-dataset-exp-002")
    m = read_manifest(root / "data")
    assert (
        m["data_id"]
        == "7e2079a2dd8da3105a2a32c172ac85695b276af87751e51652ec482b2427deee"
    )
    output = {}
    for e, d in zip(m["datasets"], m["preprocess"]["datasets"], strict=True):
        name = e["name"]
        path = Path(d["raw_path"])
        part = PopulationData.load(root, e)
        ids = np.sort(part.fit["non-targeting"])
        _, names = read_var_gene_metadata(path, "gene_id", "gene_name")
        with h5py.File(path) as f:
            y = np.array(_read_categorical_or_str(f["obs"], "gene"))
            assert np.all(y[ids] == "non-targeting")
            x = f["X"]
            a = np.stack([x[int(j)] for j in ids])
        if a.min() < 0 or not np.all(a == np.rint(a)) or a.sum(1).min() < 1:
            raise ValueError("Invalid reference counts")
        mapp = aligned(genes, names)
        x = np.log1p(a.astype(float) * (10000.0 / a.sum(1, dtype=float))[:, None])
        sd = x.std(0)
        sel = np.argsort(-sd)[:200]
        z = (x - x.mean(0)) / sd.clip(1e-8)
        corr = (z.T @ z[:, sel]) / len(ids)
        available = (mapp >= 0) & (sd[mapp] > 1.0e-7)
        c = np.zeros((len(genes), 201), "f")
        c[available, :200] = corr[mapp[available]]
        c[:, 200] = available
        np.savez(
            out / (name + ".npz"),
            features=c,
            controls=ids,
            hvg=np.array(names)[sel],
            indices=mapp,
        )
        output[name] = dict(n=len(ids), available=int(available.sum()))
        print(name, output[name])
    return output


def h1(genes):
    m = Phi.load(prep.parent / "exp_128/root_fixed")
    s = DepthLocal.load(prep.parent / "exp_131/shape.npz")
    ids = np.load(prep / "controls.npz")["train"]
    a = load("train")
    md = meta("train")
    np.testing.assert_array_equal(md["genes"], genes)
    assert np.all(md["labels"][ids] == "non-targeting")
    x = np.vstack(
        [s.project(a[q], m.codec.model.codec.basis) for q in np.array_split(ids, 96)]
    )
    p, v = local(x, s.centers)
    j, k = np.triu_indices(x.shape[1])
    u = np.column_stack(
        [x, x[:, j] * x[:, k], (p[:, :, None] * v[:, None, :14]).reshape(len(x), -1)]
    )
    # Record raw and batch/depth residualized cross correlations.
    bt = np.unique(md["batch"][ids], return_inverse=True)[1]
    nuisance = np.column_stack([np.eye(bt.max() + 1)[bt], x[:, 0], x[:, 0] ** 2])
    q = np.linalg.qr(nuisance, mode="reduced")[0]

    def normalize(z):
        z = z - z.mean(0)
        return z / np.linalg.norm(z, axis=0).clip(1.0e-8)

    u = np.column_stack([normalize(u), normalize(u - q @ (q.T @ u))])
    z = np.zeros((len(genes), u.shape[1]))
    for index in np.array_split(np.arange(len(ids)), 80):
        y = expression(pad(a[ids[index]]))
        z += y.T @ u[index]
    raw = np.load(prep / "features.npz")["covariates"]
    sd = raw[:, 202].clip(1e-5)
    z = z / (sd[:, None] * np.sqrt(len(ids)))
    np.savez(
        out / "H1.npz",
        features=raw[:, :200],
        abundance=raw[:, 200:204],
        controls=ids,
        hvg=genes[np.argsort(-sd)[:200]],
        shape=z.astype("f"),
    )
    print("H1", len(ids), z.shape)


def main():
    out.mkdir(exist_ok=True, parents=True)
    genes = np.load(prep / "features.npz")["genes"]
    r = references(genes)
    h1(genes)
    (out / "references.json").write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
