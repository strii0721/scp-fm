"""Prepare count populations and training-only target covariates for 090/091."""

from pathlib import Path
import json
import yaml
import numpy as np
import h5py
from src.preprocess.pop_fm.cache import read_manifest
from src.preprocess.pop_fm.pop_fm_preprocess import checksum, read_var_gene_metadata
from src.data.pop_fm.pop_partitions import PopulationData
from src.nn.pop_fm.beta.template import encode, expression

cfg = yaml.safe_load(Path("configs/experiments/exp_090.yaml").read_text())
root = Path(cfg["dataset"])
counts = Path(cfg["expression"]) / "counts"
out = Path("../scp-fm/outputs/exp_090")
ctrl = "non-targeting"


def inputs():
    meta = read_manifest(root / "data")
    manifest = json.loads((counts / "counts.json").read_text())
    assert (
        manifest["counts_id"] == cfg["counts_id"] and meta["data_id"] == cfg["data_id"]
    )
    for li, (e, d, b) in enumerate(
        zip(
            meta["datasets"],
            meta["preprocess"]["datasets"],
            manifest["datasets"],
            strict=True,
        )
    ):
        assert e["name"] == b["name"] == d["name"]
        f = counts / (e["name"] + ".npy")
        assert checksum(f) == b["sha256"]
        c = np.load(f, mmap_mode="r")
        assert c.dtype == np.uint16 and c.shape[1] == 6837
        part = PopulationData.load(root, e)
        yield li, meta, e, d, c, part


def field(c, ids):
    return encode(c[ids])


def prepare():
    out.mkdir(exist_ok=True, parents=True)
    data = list(inputs())
    targets = sorted(
        set().union(
            *[set(q) - {ctrl} for *_, p in data for q in (p.fit, p.validation, p.test)]
        )
    )
    roles = [
        set().union(*[set(getattr(p, k)) - {ctrl} for *_, p in data])
        for k in ["fit", "validation", "test"]
    ]
    assert not any(roles[i] & roles[j] for i in range(3) for j in range(i))
    for li, meta, e, d, c, p in data:
        rng = np.random.default_rng([9001, li])
        file = Path(cfg["expression"]) / (e["name"] + ".npy")
        assert checksum(file) == e["sha256"]
        x = np.load(file, mmap_mode="r")
        for start in range(0, len(c), 1024):
            a = c[start : start + 1024]
            if np.max(np.abs(expression(a) - x[start : start + 1024])) > 2e-6:
                raise ValueError("Misaligned count cache")
        ids, names = read_var_gene_metadata(Path(d["raw_path"]), "gene_id", "gene_name")
        idx = {g: i for i, g in enumerate(ids)}
        shared = np.array([idx[g] for g in meta["genes"]])
        lookup = {s: i for i, s in enumerate(names) if names.count(s) == 1}
        shared_names = [names[i] for i in shared]
        mapped = np.array(
            [
                shared_names.index(t) if shared_names.count(t) == 1 else -1
                for t in targets
            ]
        )
        ctl = np.sort(p.fit[ctrl])
        with h5py.File(d["raw_path"], "r") as f:
            raw = np.stack([f["X"][int(i)] for i in ctl])
        assert np.array_equal(c[ctl, :-1], raw[:, shared])
        assert np.array_equal(c[ctl].sum(1), raw.sum(1))
        y = np.log1p(raw.astype(float) * (10000 / raw.sum(1, dtype=float))[:, None])
        feats = np.zeros((len(targets), 205), "f")
        hv = np.argsort(-p.statistics["variance"])[:200]
        norm = (y - y.mean(0)) / y.std(0).clip(1e-8)
        available = np.array([lookup.get(t, -1) for t in targets])
        m = (available >= 0) & (y.std(0)[available] > 0)
        v = available[m]
        feats[m, :200] = (norm[:, v].T @ norm[:, shared[hv]]) / len(y)
        feats[m, 200:] = np.stack(
            [
                y[:, v].mean(0),
                y[:, v].std(0),
                (y[:, v] > 0).mean(0),
                np.log1p(raw[:, v].mean(0)),
                np.ones(len(v)),
            ],
            1,
        )
        base = field(c, ctl)
        np.savez(
            out / f"control_{li}.npz",
            targets=targets,
            index=mapped,
            features=feats,
            base=base,
            control_samples=np.stack(
                [field(c, rng.choice(ctl, 128, replace=False)) for _ in range(128)]
            ),
            genes=meta["genes"],
        )
        print("Control", li, len(ctl), sum(m), len(targets))
        for role in ["fit", "validation", "test"]:
            pool = getattr(p, role)
            names = sorted(set(pool) - {ctrl})
            records = []
            for t in names:
                cells = pool[t]
                records.append(
                    [field(c, cells)]
                    + [
                        field(c, rng.choice(cells, 128, replace=False))
                        for _ in range(4 if role == "fit" else 0)
                    ]
                )
            z = np.asarray(records)
            target_idx = np.array([targets.index(t) for t in names])
            np.savez(
                out / f"{role}_{li}.npz",
                z=z,
                names=names,
                target_idx=target_idx,
                size=[len(pool[t]) for t in names],
            )
            print(
                li,
                role,
                z.shape,
                "target in panel",
                sum(mapped[target_idx] >= 0),
                "descriptor",
                sum(m[target_idx]),
            )
    print("Prepared")


if __name__ == "__main__":
    prepare()
