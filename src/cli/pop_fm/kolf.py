"""Role assignment and masked CSC ingestion for the two KOLF QC screens.

The official H1 holdout labels are fixed before assigning any additional
Ensembl gene. Expression values are selected inside HDF5, never by loading
an expression column and filtering its dense values in Python.
"""

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from src.cli.pop_fm.h1 import column, path
from src.cli.pop_fm.h1 import out as prep

out = prep.parent / "exp_136"
base = Path("/archives/datasets/ai4bio_dataset/sc_perturbation/Kolf_26")
panels = ["Chromatin_Modifiers", "Metabolic_Enzymes"]
cache = Path(os.getenv("SCP_KOLF_CACHE", f"/dev/shm/scp-fm-{os.getuid()}-exp136"))
roles = ["train", "validation", "test"]


def filename(panel):
    if panel not in panels:
        raise ValueError("Unknown screen")
    return base / f"KOLF_{panel}_QC_Filtered.h5ad"


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def metadata(panel):
    with h5py.File(filename(panel)) as f:
        obs = f["obs"]
        ids = column(obs["_index"])
        channel = column(obs["channel"])
        labels = column(obs["gene_target"])
        target = column(obs["gene_target_ensembl_id"])
        gene = column(f["var/_index"])
        ens = column(f["var/gene_ids"])
        assert len(ens) == len(set(ens)) and len(set(ids)) == len(ids)
        assert set(column(obs["perturbation_type"])) == {"CRISPRi"}
        assert (obs["n_gRNA"][:] == 1).all()
        assert np.all((labels == "NTC") == (target == "NTC"))
        assert list(f["layers/counts"].attrs["shape"]) == [len(target), len(ens)]
        assert f["layers/counts"].attrs["encoding-type"] == "csc_matrix"
    return dict(
        ids=ids, channel=channel, labels=labels, target=target, raw=gene, ens=ens
    )


def h1():
    split = json.loads((prep / "split.json").read_text())
    with h5py.File(path("train")) as f:
        ids = column(f["var/gene_id"])
        genes = column(f["var/_index"])
    ids = np.array([s.split(".")[0] for s in ids])
    assert len(set(ids)) == len(ids)
    lookup = dict(zip(genes, ids))
    locked = {lookup[g]: r for r in roles for g in split[r]["names"]}
    assert len(locked) == 300
    return locked, dict(zip(ids, genes))


def align(gene, ens, lookup, vocab):
    approved = vocab["symbols"]
    alias = vocab["alias_to_symbol"]
    words = set(approved)
    groups = defaultdict(list)
    for i, (k, v) in enumerate(zip(gene, ens, strict=True)):
        a = lookup.get(v, k)
        name = a if a in words else alias.get(a, "")
        if name in words:
            priority = 0 if k == name else 1 if a == name else 2
            groups[name].append((priority, i))
    take = []
    for k in approved:
        ids = sorted(groups[k])
        if len(ids) == 0 or (len(ids) > 1 and ids[0][0] == ids[1][0]):
            take.append(-1)
        else:
            take.append(ids[0][1])
    chosen = np.array(take)
    mask = chosen >= 0
    assert len(set(chosen[mask])) == mask.sum()
    return chosen[mask], np.array(approved)[mask], mask


def assign(t, locked):
    keys = sorted(set(t) - {"NTC"} - set(locked))
    ids = np.random.default_rng(13601).permutation(keys)
    n = round(len(ids) * 0.1)
    r = dict(locked)
    for role, values in zip(
        roles, [ids[2 * n :], ids[:n], ids[n : 2 * n]], strict=True
    ):
        r.update({k: role for k in values})
    return r


def plan():
    out.mkdir(exist_ok=True, parents=True)
    raw = [metadata(k) for k in panels]
    common = set.intersection(*(set(zip(d["ids"], d["channel"])) for d in raw))
    locked, lookup = h1()
    mapping = assign(np.concatenate([d["target"] for d in raw]), locked)
    vocab = json.loads(Path("resources/cellgemma_hgnc_vocab.json").read_text())
    report = {"removed_pairs": len(common), "vocabulary": len(vocab["symbols"])}
    for i, (name, d) in enumerate(zip(panels, raw, strict=True)):
        dest = out / name
        dest.mkdir(exist_ok=True)
        select, genes, mask = align(d["raw"], d["ens"], lookup, vocab)
        gene_ids = d["ens"][select]
        symbols = dict(zip(gene_ids, genes))
        group = d["target"]
        unique = sorted(set(group) - {"NTC"})
        keep = np.array([(k, c) not in common for k, c in zip(d["ids"], d["channel"])])
        ntc = keep & (group == "NTC")
        by_role = {k: [] for k in roles}
        for j, c in enumerate(sorted(set(d["channel"]))):
            sel = np.flatnonzero(ntc & (d["channel"] == c))
            ids = np.random.default_rng([13602, i, j]).permutation(sel)
            n = round(len(ids) / 8)
            for role, v in zip(
                roles, [ids[2 * n :], ids[:n], ids[n : 2 * n]], strict=True
            ):
                by_role[role].extend(list(v))
        summary = dict(rows=len(group), genes=len(genes), omitted=[], roles={})
        for role in roles:
            keys = [k for k in unique if mapping[k] == role]
            measured = [k for k in keys if k in symbols]
            missing = set(keys) - set(measured)
            for k in sorted(missing):
                summary["omitted"].append(
                    [
                        role,
                        k,
                        str(d["labels"][group == k][0]),
                        int((keep & (group == k)).sum()),
                    ]
                )
            pos = {k: j for j, k in enumerate(gene_ids)}
            y = [np.flatnonzero(keep & (group == k)) for k in measured]
            size = np.array([len(a) for a in y], int)
            idx = np.array([pos[k] for k in measured], int)
            rows = np.concatenate(y)
            np.savez(
                dest / (role + ".npz"),
                rows=rows,
                sizes=size,
                indices=idx,
                targets=genes[idx],
                ens=np.array(measured),
                ntc=np.sort(by_role[role]),
                channels=d["channel"][rows],
            )
            summary["roles"][role] = dict(
                n=len(measured),
                ntc=len(by_role[role]),
                cells=len(rows),
                matched_h1=sum(k in locked for k in measured),
                min=int(size.min()),
                eligible=int((size >= 256).sum()),
            )
        assert (
            len(set().union(*[set(v) for v in by_role.values()]))
            == ntc.sum()
            == sum(len(v) for v in by_role.values())
        )
        np.savez(
            dest / "panel.npz",
            columns=select,
            genes=genes,
            ensembl=gene_ids,
            mask=mask,
            cell_count=len(group),
        )
        report[name] = summary
        print(name, json.dumps(summary))
    (out / "assignment.json").write_text(json.dumps(mapping, indent=2))
    (out / "plan.json").write_text(json.dumps(report, indent=2))
    print("paired barcode and channel exclusions", len(common))


def file_path(panel, part):
    if panel not in panels or part not in [*roles, "controls"]:
        raise ValueError("Invalid cache key")
    return cache / f"{panel}_{part}.npy"


def load(panel, part):
    return np.load(file_path(panel, part), mmap_mode="r")


def indices(panel):
    arrays = {
        role: dict(np.load(out / panel / (role + ".npz"), allow_pickle=False))
        for role in roles
    }
    ntc = np.concatenate([a["ntc"] for a in arrays.values()])
    d = {k: v["rows"] for k, v in arrays.items()}
    d["controls"] = ntc
    a = np.concatenate(list(d.values()))
    assert len(set(a)) == len(a)
    return d


def read_selected(dataset, start, mask):
    """Use a hyperslab for requested contiguous chunks and point selection otherwise."""
    if mask.all():
        return dataset[start : start + len(mask)]
    loc = np.flatnonzero(mask)
    z = np.empty(len(loc), dtype=dataset.dtype)
    if len(loc):
        mem = h5py.h5s.create_simple(z.shape)
        disk = dataset.id.get_space()
        disk.select_elements((start + loc).astype(np.uint64)[:, None])
        dataset.id.read(mem, disk, z)
    return z
