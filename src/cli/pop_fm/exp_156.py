"""Three-line supplementary fit with the measured total of all omitted genes."""

import hashlib
import json
import os
import sys
import time

import h5py
import numpy as np

from src.cli.pop_fm.exp_090 import ctrl, inputs
from src.cli.scp_fm.exp_154 import canonical, ids
from src.cli.scp_fm.exp_154 import out as external
from src.cli.scp_fm.screens import Selected
from src.nn.scp_fm.fit_population import fit_population, measurements
from src.nn.scp_fm.omega import OmegaFlow, training_moments
from src.preprocess.pop_fm.pop_fm_preprocess import _read_categorical_or_str

out = external.parent / "exp_156"
models = ["psi", "g4_l64", "g8_l128", "b5314"]


def training(meta, source, c, part):
    genes = np.array([*meta["genes"], "__outside__"])
    assert c.shape[1] == len(genes) == 6837
    held = {
        k
        for k, v in json.loads((external / "locked.json").read_text()).items()
        if v["role"] != "train"
    }
    synonyms = {
        canonical(t)
        for k, v in json.loads((external / "locked.json").read_text()).items()
        if k in held
        for t in v["aliases"]
    }
    with h5py.File(source["raw_path"]) as f:
        target = ids(_read_categorical_or_str(f["obs"], "gene_id"))
        labels = np.array(_read_categorical_or_str(f["obs"], "gene"))
    places = {x: j for j, x in enumerate(genes)}
    fit = {}
    used = []
    for name, j in part.fit.items():
        if name == ctrl or canonical(name) in synonyms:
            continue
        assert np.all(labels[j] == name)
        k = np.unique(target[j])
        if len(k) != 1 or k[0] not in places or k[0] in held:
            continue
        if k[0] in fit:
            raise ValueError("Duplicate target symbol")
        fit[k[0]] = j
        used.append(name)
    index = np.array([places[k] for k in fit])
    rows = np.concatenate(list(fit.values()))
    ntc = part.fit[ctrl]
    union = np.r_[ntc, rows]
    assert len(np.unique(union)) == len(union)
    assert not set(union) & set(
        np.concatenate(list(part.test.values()) + list(part.validation.values()))
    )
    assert not set(target[rows]) & (
        held | set(target[np.concatenate(list(part.test.values()))])
    )
    assert not set(used) & set(part.test)
    return (
        Selected(c, ntc),
        Selected(c, rows),
        index,
        np.array(list(map(len, fit.values()))),
        genes,
    )


def audit(m, x, path):
    m.save(path)
    saved = type(m).load(path)
    v = m.encode(x)
    z = m.coordinates(v)
    np.testing.assert_array_equal(saved.coordinates(saved.encode(x)), z)
    y = m.decode(z, seed=89)
    np.testing.assert_array_equal(y, saved.decode(z, seed=89))
    assert (
        y.dtype.kind in "iu"
        and y.shape == x.shape
        and y.min() >= 0
        and y.sum(1).min() > 0
    )
    values = dict(
        reverse=abs(v - m.encode(x[::-1])).max(),
        repeat=abs(v - m.encode(np.tile(x, (2, 1)))).max(),
        merge=abs(v - (m.encode(x[:32]) + 3 * m.encode(x[32:])) * 0.25).max(),
        chart=abs(v - m.from_coordinates(z)).max(),
    )
    assert max(values.values()) < 3.0e-4
    w = m.from_coordinates(z + 0.1 * np.random.default_rng(15601).normal(size=m.width))
    eig = np.linalg.eigvalsh(m.chart.cross.matrix(w[: m.chart.main])).min()
    assert eig >= -1.0e-6
    return dict(
        width=m.width,
        bytes=v.nbytes,
        eigenvalue=float(eig),
        outside=float(np.mean(y[:, -1] / y.sum(1))),
        **{k: float(u) for k, u in values.items()},
    )


def run(i, meta, e, d, c, part):
    t = time.monotonic()

    def log(stage):
        print(i, stage, round(time.monotonic() - t, 2), flush=True)

    p = out / e["name"]
    p.mkdir(parents=True, exist_ok=True)
    args = training(meta, d, c, part)
    ctrl, items, idx, sizes, genes = args
    print(i, e["name"], len(ctrl), len(items), len(idx))
    np.savez(
        p / "rows.npz",
        control=ctrl.rows,
        fit=items.rows,
        idx=idx,
        sizes=sizes,
        genes=genes,
    )
    bank = {}
    m = fit_population(
        *args,
        seed=15600 + 10 * i,
        workers=int(os.getenv("WORKERS", "4")),
        progress=log,
        keep=bank,
    )
    cache = training_moments(m, bank)
    x = ctrl[:128]
    values = {"psi": audit(m, x, p / "psi")}
    log("psi")
    for key, q, r in [("g4_l64", 4, 64), ("g8_l128", 8, 128), ("b5314", 8, 128)]:
        b = (
            measurements(m.field.codec.model.codec, bank["cost"], 4604)
            if key == "b5314"
            else None
        )
        v = OmegaFlow.fit_from(m, bank, q, r, b, cache)
        values[key] = audit(v, x, p / key)
        log(key)
    report = dict(
        line=e["name"],
        index=i,
        models=values,
        targets=len(idx),
        n=len(items),
        controls=len(ctrl),
        train_sha256=hashlib.sha256(items.rows.tobytes()).hexdigest(),
        seconds=time.monotonic() - t,
    )
    print(report)
    (p / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    for args in inputs():
        if not sys.argv[1:] or str(args[0]) in sys.argv[1:]:
            run(*args)
