"""Endpoint and integer population scoring. No test-response inputs to prediction."""

import json
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from scipy.spatial.distance import cdist
from scipy.cluster.vq import kmeans2
from src.nn.pop_fm.beta.template import expression, Template
from src.data.pop_fm.pop_partitions import PopulationData
from src.preprocess.pop_fm.cache import read_manifest
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.cli.scp_fm.exp_091 import out, home, cfg, source, G
from src.evaluation.pop_fm.pop_fm_eval import ReconstructionEvaluator, METRIC_FIELDS

root = Path("/sketch/chenjiahe26/pop-fm-dataset-exp-002")
raw = Path("/sketch/chenjiahe26/pop_fm_354ecd0/counts")
ctrl = "non-targeting"
K = ["sw2", "centered_sw2", "mean_l2", "variance_mae", "zero_mae", "corr_rmse"]
extra = ["mean_r2", "var_r2", "cluster_tv", "tail_error", "count_l2", "depth_w2"]
banks = []
arms = ["control", "average", "direct"] + cfg["arms"]
predictions = {}


def targets(role="test"):
    b = dict(np.load(out / f"{role}.npz"))
    actual = np.concatenate([np.load(source(role, i))["z"][:, 0] for i in range(3)])
    return b, actual


def assign(b, role="test"):
    values = {}
    for name in arms:
        if name == "control":
            z = b["base"][b["line"]]
        elif name == "average":
            z = b["average"][b["line"]]
        elif name == "direct":
            z = b["simple"]
        else:
            values[name] = np.stack(
                [
                    np.load(out / f"{name}_{seed}_{role}.npz")["pred"]
                    for seed in cfg["seeds"]
                ]
            )
            continue
        values[name] = np.stack([z] * 3)
    return values


def vector_scores(pred, b, actual):
    """Whole-condition changes, equal gene weights. Last four columns exclude the target."""
    y = actual[:, :G].astype(float)
    ref = b["base"][b["line"], :G].astype(float)
    avg = b["average"][b["line"], :G].astype(float)
    v = pred[:, :, :G].astype(float)
    result = []
    for remove in [False, True]:
        mask = np.ones_like(y)
        if remove:
            ok = np.flatnonzero(b["idx"] >= 0)
            mask[ok, b["idx"][ok]] = 0

        def cosine(a, z):
            x = (v - z) * mask
            t = (y - z) * mask
            return (x * t).sum(-1) / np.maximum(
                np.linalg.norm(x, axis=-1) * np.linalg.norm(t, axis=-1), 1e-16
            )

        err = ((v - y) * mask) ** 2
        result.extend(
            [np.sqrt(err.sum(-1)), cosine(v, ref), cosine(v, avg), err.sum(-1)]
        )
    return np.stack(result, -1)


def projection(x, stats):
    return (x - stats["mean"]) @ stats["components"][:10].T


def measure(raw, stats, centers, limit):
    z = expression(raw)
    d = cdist(projection(z, stats), centers)
    return (
        z,
        z.mean(0),
        z.var(0, ddof=1),
        np.bincount(d.argmin(1), minlength=8) / len(z),
        (d.min(1) > limit).mean(),
        raw[:, :G].mean(0),
        np.sort(np.log(raw.sum(1))),
    )


def score(y, x, stats):
    v = ReconstructionEvaluator.score(y[0][None], y=x[0][None], stats=stats, metrics=K)

    def r2(i):
        return 1 - ((y[i] - x[i]) ** 2).sum() / np.maximum(
            ((x[i] - x[i].mean()) ** 2).sum(), 1e-10
        )

    return [v[METRIC_FIELDS[k][0]][0] for k in K] + [
        r2(1),
        r2(2),
        0.5 * abs(x[3] - y[3]).sum(),
        abs(x[4] - y[4]),
        np.linalg.norm(x[5] - y[5]),
        np.sqrt(np.mean((x[6] - y[6]) ** 2)),
    ]


def job(args):
    li, r = args
    c, p, centers, limit, offset = banks[li]
    s = p.statistics
    records = []
    for ci, t in enumerate(sorted(p.test)):
        ix = offset + ci
        ref = measure(c[p.draws[t][0, r]], s, centers, limit)
        row = []
        for si, seed in enumerate(cfg["seeds"]):
            rng = np.random.default_rng([9102, li, ci, r, seed])
            x = c[rng.choice(p.fit[ctrl], 128, replace=False)]
            tem = Template(x, seed=seed)
            row.append(
                [
                    score(
                        measure(
                            x if k == "control" else tem.decode(predictions[k][si, ix]),
                            s,
                            centers,
                            limit,
                        ),
                        ref,
                        s,
                    )
                    for k in arms
                ]
            )
        records.append(row)
    np.savez(out / f"gen_{li}_{r}.npz", values=records, names=sorted(p.test), arms=arms)
    return args


def aggregate(values, lines):
    return np.mean([values[lines == i].mean(0) for i in range(3)], 0)


def summary():
    b, a = targets()
    z = np.stack([vector_scores(predictions[k], b, a) for k in arms], axis=2)
    np.savez(out / "endpoint.npz", values=z, arms=arms, names=b["names"])
    results = {}
    values = np.concatenate(
        [
            np.mean([np.load(out / f"gen_{i}_{r}.npz")["values"] for r in range(20)], 0)
            for i in range(3)
        ]
    )
    assert np.isfinite(values).all()
    v = aggregate(values.mean(1), b["line"])
    t = aggregate(z.mean(0), b["line"])
    for ai, k in enumerate(arms):
        results[k] = dict(
            generation=dict(zip(K + extra, v[ai].tolist(), strict=True)),
            endpoint=t[ai].tolist(),
        )
        print(k, "endpoint", t[ai].round(5), "generation", v[ai].round(5))
    (out / "summary.json").write_text(json.dumps(results, indent=2))


def main():
    b, a = targets()
    predictions.update(assign(b))
    for k, y in predictions.items():
        print(k, aggregate(vector_scores(y, b, a).mean(0), b["line"]).round(5))
    meta = read_manifest(root / "data")
    cm = json.loads((raw / "counts.json").read_text())
    offset = 0
    for i, e in enumerate(meta["datasets"]):
        p = PopulationData.load(root, e)
        assert np.array_equal(sorted(p.test), b["names"][b["line"] == i])
        f = raw / (e["name"] + ".npy")
        assert checksum(f) == cm["datasets"][i]["sha256"]
        c = np.load(f, mmap_mode="r")
        points = projection(expression(c[p.fit[ctrl]]), p.statistics)
        centers, _ = kmeans2(points, 8, iter=25, minit="++", seed=9110 + i)
        limit = np.quantile(cdist(points, centers).min(1), 0.95)
        banks.append((c, p, centers, limit, offset))
        offset += len(p.test)
    with get_context("fork").Pool(12) as pool:
        for item in pool.imap_unordered(
            job, [(i, r) for r in range(20) for i in range(3)]
        ):
            print("Scored", item)
    summary()


if __name__ == "__main__":
    main()
