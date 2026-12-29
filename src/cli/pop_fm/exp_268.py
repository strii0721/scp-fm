"""Controlled interactions: identify a shared sign across disjoint real backgrounds."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import operator
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.distance import cdist

from src.data.pop_fm.pop_partitions import PopulationData
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.delta import allocation
from src.nn.pop_fm.gamma.geometry import GeometricMoments
from src.preprocess.pop_fm.cache import read_manifest

ROOT = Path(__file__).resolve().parents[3]
CFG = yaml.safe_load((ROOT / "configs/experiments/exp_268.yaml").read_text())
RUN = Path(os.environ.get("POP_RUN", ROOT.parent / "scp-fm")).resolve()
OUT = Path(os.environ.get("POP_OUT", RUN / "outputs/exp_268"))
KEYS = ("alpha", "no_centers", "beta", "gamma", "delta_z", "mean")
SEEDS = CFG["seeds"]


def pairs(genes, width, seed):
    return np.random.default_rng(seed).choice(genes, (3, width, 2), replace=False)


def contrast(c, a, degree, sign):
    """All libraries keep their original totals, including non-panel counts."""
    if degree not in (2, 3) or sign not in (-1, 1):
        raise ValueError("invalid interaction")
    if len(c) != 32 or len(np.unique(a)) != a.size or a.max() >= c.shape[1] - 1:
        raise ValueError("invalid design")
    u = np.array([-1, -1, 1, 1])
    v = np.array([-1, 1, -1, 1])
    signals = (u, sign * u, v) if degree == 2 else (u, v, sign * u * v)
    y = np.repeat(c[:, None, :].astype(np.int32), 4, 1)
    for p, s in zip(a, signals, strict=True):
        w = c[:, p].sum(2, dtype=np.int32)[:, None, :]
        y[:, :, p[:, 0]] = (s > 0)[None, :, None] * w
        y[:, :, p[:, 1]] = (s < 0)[None, :, None] * w
    if y.max() > 65535:
        raise ValueError("overflow")
    np.testing.assert_array_equal(y.sum(-1), np.repeat(c.sum(1)[:, None], 4, axis=1))
    return y.reshape(128, -1).astype(np.uint16)


def known(c, idx, degree):
    signed = c[:, idx[:degree, :, 0]].astype(float) - c[:, idx[:degree, :, 1]]
    return np.array([np.sign(signed.sum(2)).prod(1).mean()])


def audit_pair(c, d, a, k):
    np.testing.assert_array_equal(np.sort(c, 0), np.sort(d, 0))
    # The four rows in each stratum have just two possible values per gene.
    # Equal pairwise joint counts follow from balanced signs and orthogonal columns.
    x, y = expression(c), expression(d)
    np.testing.assert_array_equal(np.sort(x, 0), np.sort(y, 0))
    if k == 3:
        for q in (c, d):
            vals = q[:, a[:, :, 0]].astype(float) - q[:, a[:, :, 1]]
            signs = np.sign(vals.sum(2)).reshape(32, 4, 3)
            mat = signs.transpose(0, 2, 1) @ signs
            assert not np.any(
                mat[:, np.triu_indices(3, 1)[0], np.triu_indices(3, 1)[1]]
            )
    return known(c, a, k), known(d, a, k)


def legacy(scratch):
    """Use pinned, unmodified experimental model loaders alongside the merged package."""
    import src.nn.pop_fm as pf
    import src.nn.scp_fm as sf
    from src.nn.pop_fm import alpha

    base = Path(scratch)
    for sha, paths in [
        (CFG["archived_beta"], ["src/nn/pop_fm", "src/nn/scp_fm"]),
        (CFG["archived_alpha"], ["src/nn/pop_fm/alpha/encoder_study.py"]),
    ]:
        archive = subprocess.check_output(["git", "archive", sha, *paths], cwd=ROOT)
        subprocess.run(["tar", "-x", "-C", str(base)], input=archive, check=True)
    sf.__path__.insert(0, str(base / "src/nn/scp_fm"))
    pf.__path__.append(str(base / "src/nn/pop_fm"))
    alpha.__path__.append(str(base / "src/nn/pop_fm/alpha"))
    from src.nn.pop_fm.alpha.encoder_study import build_encoder
    from src.nn.scp_fm.population_model import load_bundle

    return build_encoder, load_bundle


def frozen(factory):
    top = RUN / "outputs/exp_083"
    spec = yaml.safe_load((top / "config.yaml").read_text())
    nets = {}
    for label, method in zip(KEYS[:2], ("full", "nonlinear"), strict=True):
        nets[label] = []
        for seed in SEEDS:
            p = top / "runs" / method / f"seed_{seed}"
            raw = (p / "best.pt").read_bytes()
            assert (
                hashlib.sha256(raw).hexdigest()
                == json.loads((p / "trained.json").read_text())["sha256"]
            )
            model = factory(spec, method, seed)
            import io

            model.load_state_dict(
                torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)[
                    "model"
                ]
            )
            nets[label].append(model.eval().requires_grad_(False))
    return nets


class Encoders:
    def __init__(self, nets, beta):
        self.nets = nets
        self.beta = beta
        self.gamma = GeometricMoments()

    @torch.inference_mode()
    def __call__(self, c):
        x = expression(c)
        z = {
            k: np.stack([m(torch.from_numpy(x)[None]).flatten().numpy() for m in group])
            for k, group in self.nets.items()
        }
        z["gamma"] = self.gamma.flat(self.gamma.encode(x))[None]
        z["delta_z"] = allocation.stats(c).flatten()[None]
        z["mean"] = x.mean(0, dtype=np.float64)[None]
        z["beta"] = np.asarray(self.beta.coordinates(self.beta.encode(c)))[None]
        assert all(np.isfinite(q).all() for q in z.values())
        return z


def relative(a, b):
    a, b = a.astype(float), b.astype(float)
    return np.linalg.norm(a - b, axis=-1) / np.maximum(
        1e-16, np.linalg.norm(a, axis=-1)
    )


def test_pair(a, b):
    """Two signs x train seeds x code dimensions on two independent backgrounds."""
    z = np.stack([a, b], axis=1).astype(float)
    d = np.linalg.norm(z[:, 0, None] - z[None, :, 1], axis=-1)
    yes = np.stack([d[0, 0], d[1, 1], d[0, 0], d[1, 1]])
    no = np.stack([d[0, 1], d[1, 0], d[1, 0], d[0, 1]])
    gap = no - yes
    tol = 1e-7 * np.maximum(yes, no) + 1e-11
    acc = 0.5 + 0.5 * np.sign(gap) * (np.abs(gap) > tol)
    signal = np.linalg.norm(z[0] - z[1], axis=-1).mean(0)
    noise = yes.mean(0)
    return np.stack(
        [acc.mean(0), signal, noise, signal / np.maximum(1e-15, noise)], axis=1
    )


def paired_match(a, b):
    """Cancel the background using two queries, only for the post hoc analysis."""
    z = np.stack([a, b]).astype(float)
    delta = z[:, 0] - z[:, 1]
    length = np.linalg.norm(delta, axis=-1)
    scale = np.linalg.norm(z, axis=-1).mean(axis=1)
    good = (length > 1e-7 * scale).all(axis=0)
    cosine = np.sum(delta[0] * delta[1], axis=-1) / np.maximum(
        1e-100, length.prod(axis=0)
    )
    return 0.5 + 0.5 * np.sign(cosine) * good * (np.abs(cosine) > 1e-6)


def retrieval(real, key):
    # Keep both halves of each target, compare only within cell line.
    scores = []
    n = len(real)
    for seed in range(len(real[0][0][key])):
        a, b = [np.stack([z[side][key][seed] for z in real]) for side in (0, 1)]
        d = cdist(a, b)

        def hit(t):
            close = np.isclose(t, t.min(1)[:, None], atol=1e-11, rtol=1e-7)
            return np.diag(close) / close.sum(1)

        scores.append((hit(d) + hit(d.T)) / 2)
    return np.stack(scores).T.reshape(n, -1)


def run(scratch, *, paired=False):
    from src.preprocess.pop_fm.pop_fm_preprocess import checksum

    build, load = legacy(scratch)
    nets = frozen(build)
    droot = Path(CFG["dataset"])
    counts = Path(CFG["counts"])
    meta = read_manifest(droot / "data")
    manifest = json.loads((counts / "counts.json").read_text())
    assert (
        manifest["counts_id"] == CFG["counts_id"] and meta["data_id"] == CFG["data_id"]
    )
    print("ready", flush=True)
    for i, entry in enumerate(meta["datasets"]):
        line = entry["name"]
        save = OUT / (line + ".json")
        if save.exists():
            raise FileExistsError(str(save))
        model, ident = load(RUN / "outputs/exp_234" / line / "m2816")
        assert model.width == 3574 and list(model.genes) == [
            *meta["genes"],
            "__outside__",
        ]
        panel = PopulationData.load(droot, entry)
        source = counts / (line + ".npy")
        spec = manifest["datasets"][i]
        assert spec["name"] == line and checksum(source) == spec["sha256"]
        raw = np.load(source, mmap_mode="r")
        enc = Encoders(nets, model)
        real = []
        result = []
        for j, target in enumerate(sorted(panel.test)):
            idx = panel.draws[target][:, 0, :]
            assert idx.shape == (2, 128) and len(np.unique(idx)) == 256
            ca, cb = raw[idx]
            za, zb = enc(ca), enc(cb)
            real.append((za, zb))
            order = enc(ca[::-1].copy())
            twice = enc(np.tile(ca, (2, 1)))
            delta = allocation.encode(ca)
            np.testing.assert_array_equal(
                allocation.recover(delta), allocation.canonical(ca)
            )
            row = {
                "target": target,
                "line": line,
                "model": ident,
                "extra": len(delta.allocation),
                "invariance": {
                    k: [float(relative(za[k], q[k]).max()) for q in (order, twice)]
                    for k in KEYS
                },
            }
            chosen = pairs(6836, CFG["width"], [CFG["seed"], i, j])
            for degree in [2, 3]:
                alt = []
                for base in (ca, cb):
                    cp, cm = [contrast(base[:32], chosen, degree, s) for s in [1, -1]]
                    kp, km = audit_pair(cp, cm, chosen, degree)
                    plus, minus = enc(cp), enc(cm)
                    plus["positive"] = kp[None]
                    minus["positive"] = km[None]
                    alt.append({k: np.stack([plus[k], minus[k]]) for k in plus})
                v = {k: test_pair(alt[0][k], alt[1][k]).tolist() for k in alt[0]}
                assert v["mean"][0][0] == v["delta_z"][0][0] == 0.5
                if paired:
                    u = {k: paired_match(alt[0][k], alt[1][k]).tolist() for k in alt[0]}
                    assert (
                        u["positive"] == [1.0]
                        and u["mean"] == [0.5]
                        and u["delta_z"] == [0.5]
                    )
                    row["paired_" + str(degree)] = u
                row[str(degree)] = v
            result.append(row)
            if j % 5 == 0:
                print(line, j, flush=True)
        for row in result:
            row["real"] = {}
        for k in KEYS:
            for row, value in zip(result, retrieval(real, k), strict=True):
                row["real"][k] = value.tolist()
        save.write_text(json.dumps(result, ensure_ascii=False))
        print("done", line, len(result), flush=True)
        del real


def bootstrap_weights(targets, lines, seed, draws):
    """Resample target identities, preserving cross-line clusters and equal line weights."""
    unique, inv = np.unique(targets, return_inverse=True)
    rng = np.random.default_rng(seed)
    count = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), draws)
    weights = np.vstack([np.ones((1, len(targets))), count[:, inv]])
    for name in np.unique(lines):
        k = lines == name
        z = weights[:, k].sum(1)
        if z.min() < 1:
            raise ValueError("empty panel")
        weights[:, k] /= z[:, None]
    return weights / len(np.unique(lines))


def summarize():
    rows = functools.reduce(
        operator.iadd,
        [
            json.loads((OUT / (n + ".json")).read_text())
            for n in [
                "Replogle_22_RPE1",
                "Nadig_24_Jurkat",
                "Replogle_22_K562_essential",
            ]
        ],
        [],
    )
    lines = np.array([r["line"] for r in rows])
    names = [r["target"] for r in rows]
    assert len(rows) == 71 and len(set(names)) == 55
    w = bootstrap_weights(names, lines, CFG["seed"], CFG["bootstrap"])

    def interval(x):
        m = w @ np.asarray(x)
        return [m[0], *np.quantile(m[1:], [0.025, 0.975, 0.005])]

    result = {
        "n": len(rows),
        "targets": len(set(names)),
        "delta_extra": int(np.median([r["extra"] for r in rows])),
        "chance": np.mean(1 / np.unique(lines, return_counts=True)[1]),
        "methods": {},
    }
    for k in (*KEYS, "positive"):
        info = {}
        if k != "positive":
            info["real"] = interval([np.mean(r["real"][k]) for r in rows])
            info["max_error"] = np.max(
                [r["invariance"][k] for r in rows], axis=0
            ).tolist()
        for j in ("2", "3"):
            obs = np.array([r[j][k] for r in rows])
            if "paired_" + j in rows[0]:
                info["paired_" + j] = interval(
                    [np.mean(r["paired_" + j][k]) for r in rows]
                )
            info[j] = {
                "hit": interval(obs[:, :, 0].mean(1)),
                "seed_hits": (w[0] @ obs[:, :, 0]).tolist(),
                "ratio": float(np.median(obs[:, :, 3])),
                "distance": float(np.median(obs[:, :, 1])),
            }
        result["methods"][k] = info
        print(k, *[np.round(info[j]["hit"], 5) for j in ("2", "3")])
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--paired", action="store_true")
    args = p.parse_args()
    if args.paired:
        OUT = OUT / "paired"
    OUT.mkdir(exist_ok=True, parents=True)
    if not args.summarize:
        with tempfile.TemporaryDirectory() as d:
            run(d, paired=args.paired)
    summarize()
