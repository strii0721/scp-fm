"""External profiles of query genes, excluding every main-screen intervention."""

import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

from src.cli.pop_fm import kolf
from src.cli.pop_fm.h1 import column
from src.data.pop_fm.pop_partitions import PopulationData
from src.preprocess.pop_fm.cache import read_manifest
from src.preprocess.pop_fm.pop_fm_preprocess import (
    _read_categorical_or_str,
    read_var_gene_metadata,
)

out = kolf.out.parent / "exp_154"
root = Path("/sketch/chenjiahe26/pop-fm-dataset-exp-002")
vocab = json.loads(Path("resources/cellgemma_hgnc_vocab.json").read_text())
approved = set(vocab["symbols"])


def canonical(name):
    return name if name in approved else vocab["alias_to_symbol"].get(name, name)


def ids(genes):
    return np.array([s.split(".")[0] for s in genes])


def locked_set():
    locked = json.loads((kolf.out / "assignment.json").read_text())
    names = defaultdict(set)
    primary, lookup = kolf.h1()
    assert set(primary) <= set(locked)
    for k in primary:
        names[k].add(lookup[k])
    raw_ids = set()
    for panel in kolf.panels:
        d = kolf.metadata(panel)
        raw_ids.update(d["ids"])
        for g, target in zip(d["labels"], d["target"], strict=True):
            if target != "NTC":
                assert target in locked
                names[target].add(g)
        u = np.load(kolf.out / panel / "panel.npz")
        for k, g in zip(u["ensembl"], u["genes"], strict=True):
            if k in locked:
                names[k].add(g)
    assert set(names) == set(locked)
    excluded = {canonical(x) for g in names.values() for x in g}
    order = np.array(sorted(locked))
    audit = {k: dict(role=locked[k], aliases=sorted(names[k])) for k in order}
    (out / "locked.json").write_text(json.dumps(audit, indent=2))
    return order, excluded, raw_ids


def matches(source, queries):
    count = Counter(source)
    where = {k: i for i, k in enumerate(source) if count[k] == 1}
    ix = np.array([where.get(k, -1) for k in queries])
    return ix


def aggregate(label, x, lib, batch, target, rows, ix, queries, summary):
    if (
        not np.all(np.isfinite(x))
        or np.any(x < 0)
        or not np.all(x == np.rint(x))
        or np.any(lib <= 0)
    ):
        raise ValueError("Expected finite nonnegative counts and library sizes")
    names = np.unique(target)
    assert len(set(rows)) == len(rows) and not set(names) & set(queries)
    x = np.log1p(x.astype("f") * (1.0e4 / lib.astype("f"))[:, None])
    residual = x.copy()
    rng = np.random.default_rng(15403)
    # Batch intercept and the first two powers of standardized library depth.
    for b in np.unique(batch):
        i = np.flatnonzero(batch == b)
        v = np.log(lib[i].astype(float))
        v = (v - v.mean()) / v.std().clip(1.0e-6)
        z = np.column_stack([np.ones(len(i)), v, v * v])
        residual[i] -= z @ np.linalg.lstsq(z, residual[i], rcond=1.0e-8)[0]
    a = []
    nt = []
    side = np.empty(len(x), dtype=np.int8)
    for k in names:
        j = np.flatnonzero(target == k)
        assert len(j) >= 64
        nt.append(len(j))
        u, v = np.array_split(rng.permutation(j), 2)
        side[u] = 0
        side[v] = 1
        a.append(
            [[m[part].mean(0, dtype=float) for part in [u, v]] for m in [x, residual]]
        )
    a = np.asarray(a, dtype="f")
    good = (ix >= 0) & (x.std(0) > 1.0e-7)

    def corr(t):
        u = t - t.mean(0)
        den = np.linalg.norm(u, axis=0)
        w = u[:, 0] * u[:, 1]
        return w.sum(0) / (den[0] * den[1]).clip(1.0e-9)

    reliability = np.array([corr(a[:, j]) for j in range(2)])
    np.savez(
        out / f"{label}.npz",
        query=queries,
        genes=ix,
        usable=good,
        names=names,
        sizes=np.array(nt),
        values=a,
        reliability=reliability,
        rows=rows,
        side=side,
        group=np.searchsorted(names, target),
    )
    report = dict(
        **summary,
        targets=len(names),
        cells=len(rows),
        available=int(good.sum()),
        batches=len(set(batch)),
        targets_excluded=int(len(set(names) & set(queries))),
        minimum=min(nt),
        median_correlation=np.median(reliability[:, good], axis=1).tolist(),
        rows_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
    )
    print(label, report)
    return report


def independent(e, d, query, excluded):
    path = Path(d["raw_path"])
    meta = PopulationData.load(root, e)
    es, _ = read_var_gene_metadata(path, "gene_id", "gene_name")
    ix = matches(ids(es), query)
    selected = {}
    with h5py.File(path) as f:
        o = f["obs"]
        label = np.asarray(_read_categorical_or_str(o, "gene"))
        tid = ids(_read_categorical_or_str(o, "gene_id"))
        group = np.asarray(_read_categorical_or_str(o, "gem_group"))
        n = 0
        for name, rows in meta.fit.items():
            if name == "non-targeting":
                continue
            assert np.all(label[rows] == name)
            ts = set(tid[rows])
            if len(ts) != 1:
                continue
            k = next(iter(ts))
            if k in query or canonical(name) in excluded:
                n += 1
                continue
            if k.startswith("ENSG") and len(rows) >= 64:
                selected.setdefault(k, []).extend(rows)
        keep = np.sort(np.concatenate([np.asarray(g, int) for g in selected.values()]))
        assert not set(keep) & set(np.concatenate(list(meta.test.values())))
        assert not set(keep) & set(np.concatenate(list(meta.validation.values())))
        lib = np.empty(len(keep), float)
        x = np.zeros((len(keep), len(ix)), "f")
        # Dense matrices use contiguous runs of the eligible, ordered training rows only.
        data = f["X"]
        start = np.r_[0, np.flatnonzero(np.diff(keep) > 1) + 1, len(keep)]
        for lo, hi in zip(start[:-1], start[1:], strict=True):
            w = data[keep[lo] : keep[hi - 1] + 1]
            lib[lo:hi] = w.sum(1, dtype=float)
            x[lo:hi, ix >= 0] = w[:, ix[ix >= 0]]
    return aggregate(
        e["name"],
        x,
        lib,
        group[keep],
        tid[keep],
        keep,
        ix,
        query,
        dict(excluded_conditions=n, scale="measured sum", source=str(path)),
    )


def selected_values(data, i):
    if not len(i):
        return np.empty((0,), dtype=data.dtype)
    # Data are CSC. Select by row using the public indices before reading any values.
    space = data.id.get_space()
    space.select_elements(np.asarray(i, dtype=np.uint64)[:, None])
    result = np.empty(len(i), dtype=data.dtype)
    data.id.read(h5py.h5s.create_simple(result.shape), space, result)
    return result


def strong(query, excluded, raw_ids):
    path = kolf.base / "KOLF_Strong_Perturbations.h5ad"
    with h5py.File(path) as f:
        o = f["obs"]
        uid = column(o["_index"])
        target = ids(column(o["gene_target_ensembl_id"]))
        name = column(o["gene_target"])
        assert np.all(o["n_gRNA"][:] == 1)
        common = np.array([x in raw_ids for x in uid])
        ok = (
            (target != "NTC")
            & ~common
            & ~np.isin(target, query)
            & np.char.startswith(target, "ENSG")
        )
        ok &= np.array([canonical(k) not in excluded for k in name])
        count = Counter(target[ok])
        keep = np.flatnonzero(ok & np.array([count[k] >= 64 for k in target]))
        assert not set(uid[keep]) & raw_ids
        ix = matches(ids(column(f["var/gene_ids"])), query)
        lib = o["n_UMI_counts"][:][keep]
        batch = column(o["channel"])[keep]
        table = f["layers/counts"]
        assert table.attrs["encoding-type"] == "csc_matrix"
        rows = table["indices"]
        ptr = table["indptr"][:]
        data = table["data"]
        lookup = np.full(len(target), -1, dtype=int)
        lookup[keep] = np.arange(len(keep))
        x = np.zeros((len(keep), len(ix)), "f")
        tic = time.monotonic()
        for j in np.argsort(ix):
            k = ix[j]
            if k < 0:
                continue
            a, b = ptr[k : k + 2]
            row = lookup[rows[a:b]]
            pos = np.flatnonzero(row >= 0)
            x[row[pos], j] = selected_values(data, a + pos)
        print("CSC seconds", time.monotonic() - tic)
    return aggregate(
        "KOLF_aux",
        x,
        lib,
        batch,
        target[keep],
        keep,
        ix,
        query,
        dict(
            excluded_conditions=len(set(target) - set(target[keep])),
            overlapping_barcodes=int(common.sum()),
            scale="recorded UMI count",
            source=str(path),
        ),
    )


if __name__ == "__main__":
    out.mkdir(exist_ok=True, parents=True)
    q, excluded, raw_ids = locked_set()
    m = read_manifest(root / "data")
    assert (
        m["data_id"]
        == "7e2079a2dd8da3105a2a32c172ac85695b276af87751e51652ec482b2427deee"
    )
    report = {}
    for entry, d in zip(m["datasets"], m["preprocess"]["datasets"], strict=True):
        report[entry["name"]] = independent(entry, d, q, excluded)
    report["KOLF_aux"] = strong(q, excluded, raw_ids)
    (out / "audit.json").write_text(json.dumps(report, indent=2))
