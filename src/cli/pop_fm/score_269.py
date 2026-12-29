"""Fixed-protocol scoring of neural population codes, validation by default."""

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA

from src.cli.pop_fm.exp_269 import design, file_for, jobs
from src.data.pop_fm.observed import CONFIG as C
from src.data.pop_fm.observed import OUT, ROLES, draw_groups, read, save_json
from src.evaluation.pop_fm.bootstrap.pop_bootstrap import METRICS
from src.evaluation.pop_fm.bootstrap.pop_bootstrap_cpu import bootstrap_cpu
from src.evaluation.pop_fm.bootstrap.pop_bootstrap_gpu import bootstrap_gpu
from src.evaluation.pop_fm.metrics.pop_mmd import fit_bandwidths
from src.evaluation.pop_fm.refine_scores import score_batch
from src.nn.pop_fm.alpha.neural_population import NeuralPopulation, pool


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(panel):
    """The train-only metric basis is shared unchanged by validation and test."""
    path = OUT / panel / "metrics.npz"
    source = json.loads((path.parent / "audit.json").read_text())["train"]
    if not path.is_file():
        x, _, _, raw = read(panel, "train")
        assert raw == source["sha256"]
        seed = C["score_seed"] + list(C["datasets"]).index(panel)
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(x), 8192, replace=False)
        b = x[idx]
        del x
        pca = PCA(n_components=50, svd_solver="randomized", random_state=seed).fit(b)
        directions = rng.normal(size=(50, 256))
        directions /= np.linalg.norm(directions, axis=0)
        selected = np.argsort(-b.var(axis=0, dtype=float), kind="stable")[:200]
        bandwidths = fit_bandwidths(
            b, [np.arange(len(b))], seed=seed, scales=[0.5, 1.0, 2.0]
        )
        temp = path.with_name("metrics.tmp.npz")
        np.savez(
            temp,
            mean=pca.mean_,
            components=pca.components_,
            directions=directions,
            selected=selected,
            mmd_bandwidths=bandwidths,
            train=raw,
            indices=idx,
            seed=seed,
        )
        temp.replace(path)
    with np.load(path) as f:
        assert str(f["train"]) == source["sha256"]
        return dict(f), digest(path)


def load_model(panel, d, random, seed, genes):
    path = file_for(panel, d, random, seed)
    rec = json.loads(path.with_suffix(".json").read_text())
    audit = json.loads((path.parent / "audit.json").read_text())
    assert (
        seed == rec["seed"]
        and rec["sha256"] == digest(path)
        and all(rec["source"][r] == audit[r]["sha256"] for r in ("train", "val"))
    )
    model = NeuralPopulation.load(path)
    np.testing.assert_array_equal(genes, model.genes)
    return model, rec["sha256"]


def reference(x, ids, stats, device):
    d = {
        **bootstrap_cpu(x, ids, stats),
        **bootstrap_gpu(x, ids, stats, device=device, batch_size=48),
    }
    out = np.stack([d[k] for k in METRICS], axis=1)
    assert np.isfinite(out).all()
    return out


def nearest(y, x):
    """RMS distance to nearest support point, a lower bound on full W2."""
    ref = x.astype(np.float64)
    norm = np.einsum("ij,ij->i", ref, ref)
    out = []
    for b in y:
        a = b.astype(np.float64)
        cost = np.einsum("ij,ij->i", a, a)[:, None] + norm[None, :] - 2 * a @ ref.T
        # Recompute the distance directly to make identical matches exact.
        delta = a - ref[cost.argmin(1)]
        out.append(np.sqrt(np.einsum("ij,ij->", delta, delta) / len(a)))
    return np.asarray(out)


def score(x, y, stats):
    ref = np.broadcast_to(x, y.shape)
    eligible = np.ptp(ref[:, :, stats["selected"]], axis=1) > 0
    e = score_batch({"y": y}, ref, stats, eligible)["y"]
    low = nearest(y, x)
    if not np.isfinite(e).all() or (low > e[:, METRICS.index("w2")] + 1.0e-6).any():
        raise ArithmeticError("Invalid metric or nearest-point bound")
    return np.column_stack((e, low))


def summarize(a, tau):
    # C,R,M. R represents one generated population per condition.
    per = a.mean(axis=0)
    avg = per.mean(0)
    return {
        "mean": avg.tolist(),
        "rounds": per.tolist(),
        "count": int((avg[: len(METRICS)] <= tau).sum()),
        "joint": int((per[:, : len(METRICS)] <= tau).all(1).sum()),
    }


def modes(d, random, full):
    return (
        ("soft", "nearest", "balanced")
        if full or (d == 128 and not random)
        else ("balanced",)
    )


@torch.inference_mode()
def predictions(model, x, how, seeds, stats):
    h = model.cells(x)
    pred = model.net.expected(torch.from_numpy(h)).numpy()
    mse = float(np.square(pred - x, dtype=float).mean())
    base = float(np.square(stats["mean"] - x, dtype=float).mean())
    cache = {}
    for method in how:
        z = pool(h, model.anchors, model.temperature, method)
        p, v = model.unpack(z)
        positive = p > 0
        mean = p[positive] @ model.net.expected(v[positive]).numpy()
        cache[method] = (
            np.stack([model.generate(z, len(x), s) for s in seeds]),
            [
                mse,
                base,
                float(1 / (p @ p)),
                float(np.linalg.norm(mean - x.mean(0, dtype=float))),
            ],
        )
    return cache


def score_panel(panel, role, seeds, dest, device, workers, extra=None):
    start = time.perf_counter()
    stats, sha = prepare(panel)
    data, labels, genes, raw = read(panel, role)
    n, r, b = C["cells"], C["draws"], C["bootstrap"]
    base = C["score_seed"]
    ids = draw_groups(labels, panel, role, base)
    ix = np.stack([a[:n] for a in ids.values()])
    inputs = data[ix]
    del data
    audit = json.loads((OUT / panel / "audit.json").read_text())[role]
    if role == "val":
        assert raw == audit["sha256"] and seeds == [17]
    assert len(ids) == audit["eligible"] and all(len(set(row)) == n for row in ix)
    if len(np.unique(ix)) != ix.size:
        raise ValueError("overlapping inputs")
    dest = Path(dest) / panel
    dest.mkdir(exist_ok=True, parents=True)
    meta = {
        "panel": panel,
        "role": role,
        "seed": base,
        "metrics": list(METRICS) + ["nearest"],
        "aux_fields": [
            "cell_mse",
            "baseline_mse",
            "effective_centers",
            "expectation_mean_l2",
        ],
        "n": n,
        "conditions": list(ids),
        "input_hash": hashlib.sha256(ix.tobytes()).hexdigest(),
        "counts": raw,
        "basis": sha,
        "seeds": seeds,
        "rounds": r,
        "bootstrap": b,
        "models": {},
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "code": digest(__file__),
    }
    save_json(dest / "design.json", meta)
    pref = [base, list(C["datasets"]).index(panel), ROLES.index(role)]
    ref = []
    for j, x in enumerate(inputs):
        positions = np.random.default_rng([*pref, j, 0]).integers(0, n, (b, n))
        ref.append(reference(x, positions, stats, device))
        if j % 10 == 0:
            print(
                panel,
                role,
                "reference",
                j + 1,
                len(ids),
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    ref = np.stack(ref)
    tau = np.sort(ref.mean(axis=0), axis=0)[int(np.ceil(0.95 * b)) - 1]
    np.savez_compressed(dest / "reference.npz", ids=ix, ref=ref, tau=tau)
    print("tau", tau, flush=True)
    result = {}

    def write(name, arr, aux=None):
        a = np.asarray([q.result() for q in arr])
        assert a.shape == (len(ids), r, len(METRICS) + 1)
        path = dest / (name + ".npz")
        np.savez_compressed(path, a=a, aux=[] if aux is None else np.asarray(aux))
        value = summarize(a, tau)
        if aux is not None:
            value["aux"] = np.mean(aux, axis=0).tolist()
        value["sha256"] = digest(path)
        result[name] = value
        print(
            panel,
            role,
            name,
            value["count"],
            value["joint"],
            np.round(value["mean"], 6),
            round(time.perf_counter() - start, 2),
            flush=True,
        )

    def schedule(executor, build, keys):
        pending = {k: [] for k in keys}
        aux = {k: [] for k in keys}
        for j, x in enumerate(inputs):
            draws = [[*pref, j, 1, seed, t] for t in range(r)]
            outputs = build(x, draws)
            for k in keys:
                y, info = outputs[k]
                pending[k].append(executor.submit(score, x, y, stats))
                if info is not None:
                    aux[k].append(info)
                if len(pending[k]) >= 2 * workers:
                    pending[k][-2 * workers].result()
        for k in keys:
            write(k + "_" + str(seed), pending[k], aux[k] or None)

    def resample(x, draws):
        y = np.stack([x[np.random.default_rng(s).integers(n, size=n)] for s in draws])
        return {"empirical": (y, None)}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for seed in seeds:
            schedule(executor, resample, ["empirical"])
            if extra is not None:
                schedule(executor, extra, ["gamma"])
            for d, random in jobs():
                model, h = load_model(panel, d, random, seed, genes)
                label = design(d, random)
                meta["models"][label + "_" + str(seed)] = h
                names = modes(d, random, role == "val")

                def build(x, draws, model=model, names=names, label=label):
                    pred = predictions(model, x, names, draws, stats)
                    return {label + "_" + k: v for k, v in pred.items()}

                schedule(executor, build, [label + "_" + m for m in names])
                del model
    meta["reference"] = digest(dest / "reference.npz")
    save_json(dest / "summary.json", {**meta, "tau": tau.tolist(), "results": result})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--panels", nargs="+", choices=list(C["datasets"]), default=list(C["datasets"])
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    for panel in args.panels:
        score_panel(panel, "val", [17], OUT / "val", args.device, args.workers)


if __name__ == "__main__":
    main()
