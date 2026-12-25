"""Paired re-evaluation of a frozen full-condition dictionary."""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from src.cli.interval_population import dataset
from src.cli.pop_diagnosis import read, revision
from src.cli.preprocess import exclusive
from src.evaluation.pop_diagnosis import (
    Sample,
    comparison,
    condition_samples,
    de,
    interval,
    read_rows,
    rng,
    save_rows,
)
from src.nn.block_population import BlockPopulation
from src.nn.restore_blocks import PopFMBlocks
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config, save_effective_config
from src.utils.io import atomic_json_save


def make_model(old, bits, device):
    if bits not in (32, 64):
        raise ValueError("Invalid precision")
    base = old._net
    basis = {
        "location": base.loc,
        "loadings": base.v,
        "variance": base.scale.square().float(),
    }
    model = BlockPopulation(
        basis,
        base.width,
        base.tree,
        device,
        cross_dtype={32: torch.float32, 64: torch.float64}[bits],
    )
    torch.testing.assert_close(model.scale, base.scale, rtol=0, atol=0)
    return model


def mean_contrast(table, key, ref, draws):
    a = np.array([x[key] - x[ref] for x in table])
    lo, hi = interval(a[draws].mean(1))
    return {"delta": a.mean(), "lo": lo, "hi": hi}


def original(cfg):
    base = Path(cfg["source"])
    src = load_config(base / "config.yaml")
    if (
        src["study"] != cfg["study"]
        or src["evaluation"] != cfg["evaluation"]
        or src["seeds"] != cfg["seeds"]
    ):
        raise ValueError("Different dataset or evaluation")
    if (src["method"]["width"], src["method"]["depth"], src["method"]["block"]) != (
        cfg["width"],
        cfg["depth"],
        2,
    ):
        raise ValueError("Mismatched trained model")
    ctx = {}
    for seed in cfg["seeds"]:
        for arm, folder in [
            ("iid", base / "full_iid"),
            ("measured", base / "shared" / "resample"),
        ]:
            root = folder / f"seed_{seed}"
            if read(root / "score.json")["revision"] != cfg["source_commit"]:
                raise ValueError("Archive has a different revision")
            for row in read_rows(root / "conditions.csv"):
                key = (row["target"], seed, int(row["round"]), arm)
                if key in ctx:
                    raise ValueError("Duplicated cell population")
                ctx[key] = float(row["ov100"])
    return ctx


def relative_diagnostics(net, code, x, order):
    recovered = net.recover(code)
    y = net.support(recovered, len(x))
    expected = net.tree.encode(x)[order]
    actual = net.support_leaves(recovered, len(x))
    return y.cpu().numpy(), {
        "wrong": int((expected != actual).sum().item()),
        "entries": int(expected.numel()),
        "absent": int((~x.bool().any(0) & y.bool().any(0)).sum().item()),
        "bytes": code.bytes_used(),
        "rank": len(recovered.scores),
    }


@torch.inference_mode()
def evaluate(cfg, home, device):
    old = original(cfg)
    data = dataset(cfg, False)
    model = PopFMBlocks.from_condition(cfg["source"], device=device)
    if tuple(data.genes) != model.genes:
        raise ValueError("Gene order mismatch")
    nets = {b: make_model(model, b, device) for b in cfg["precision"]}
    controls = Sample.from_cells(data.x[data.c2], device)
    alpha = cfg["evaluation"]["fdr"]
    rows = []
    summary = []
    for j, label in enumerate(sorted(data.test)):
        expr = data.x[data.test[label]]
        x = torch.as_tensor(expr, device=device)
        z = {k: m.encode(x) for k, m in nets.items()}
        # Only evaluation has access to cell identities. Decoder sees aggregate moments.
        order = nets[32].project(x)[:, 0].argsort(stable=True)
        pools = {"aligned": expr[order.cpu().numpy()]}
        rec = {"condition": label, "n": len(x)}
        for b, net in nets.items():
            y, info = relative_diagnostics(net, z[b], x, order)
            pools[f"d{b}"] = y
            rec.update({f"{name}_{b}": v for name, v in info.items()})
        if 64 in nets:
            assert torch.equal(z[64].cross.float(), z[32].cross)
            for field in ("gram", "weighted"):
                assert torch.equal(getattr(z[32], field), getattr(z[64], field))
        real = de(Sample.from_cells(expr, device), controls, alpha)
        per = []
        for seed in cfg["seeds"]:
            for r in range(cfg["evaluation"]["rounds"]):
                pos = rng(cfg, cfg["sampling_stream"], seed, r, j).integers(
                    len(x), size=len(x)
                )
                scores = {}
                for key, population in pools.items():
                    est = de(
                        Sample.from_cells(population[pos], device), controls, alpha
                    )
                    scores[key] = comparison(real, est, 100)[0]
                expected = old.pop((label, seed, r, "iid"))
                if scores["d32"] != expected:
                    raise ValueError(
                        f"Cannot reproduce archived score for {label}, {seed}, {r}: {scores['d32']} vs {expected}"
                    )
                scores["real"] = old.pop((label, seed, r, "measured"))
                rows.append(dict(condition=label, seed=seed, round=r, **scores))
                per.append(scores)
        summary.append(
            dict(**rec, **{k: float(np.mean([s[k] for s in per])) for k in per[0]})
        )
        print(j + 1, label, summary[-1], flush=True)
    if old or len(summary) != cfg["study"]["targets"][-1]:
        raise ValueError("Incomplete archive")
    save_rows(home / "observations.csv", rows)
    save_rows(home / "conditions.csv", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--gpus", default="0")
    p.add_argument("--stage", choices=["all"], default="all")
    args = p.parse_args()
    if not args.gpus.isdecimal():
        p.error("Select one GPU")
    cfg = load_config(args.config)
    home = Path("outputs") / cfg["runtime"]["exp_name"]
    with exclusive(home / "audit.lock"):
        if (home / "results.json").exists():
            raise ValueError("Existing audit results")
        save_effective_config(cfg, home / "config.yaml")
        table = evaluate(cfg, home, "cuda:0")
        draws = condition_samples(cfg, len(table))
        report = import_module(cfg["report"]).summarize(table, draws)
        save_rows(home / "scores.csv", report)
        paths = ("scores.csv", "conditions.csv", "observations.csv", "config.yaml")
        obj = {
            "revision": revision(),
            "scores": report,
            "files": {k: checksum(home / k) for k in paths},
        }
        atomic_json_save(obj, home / "results.json")
        print(report, flush=True)


if __name__ == "__main__":
    main()
