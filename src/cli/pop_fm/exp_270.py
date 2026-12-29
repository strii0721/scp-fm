"""Frozen held-out evaluation with an independent cell-resampling control."""

import argparse
import hashlib
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.cli.pop_fm.exp_269 import file_for, jobs
from src.cli.pop_fm.score_269 import digest, score_panel
from src.data.pop_fm.observed import BASE, draw_groups, read, save_json
from src.data.pop_fm.observed import CONFIG as C
from src.data.pop_fm.observed import OUT as TRAIN
from src.nn.pop_fm.gamma.geometry import GeometricMoments

OUT = BASE / "outputs/exp_270"
NAMES = (
    "learned_32_balanced",
    "learned_128_soft",
    "learned_128_nearest",
    "learned_128_balanced",
    "learned_512_balanced",
    "random_128_balanced",
)
PANELS = {"rpe1": 89, "norman": 101}


@lru_cache(maxsize=8)
def same_training_source(revision):
    """A fresh checkout of the experiment tip may contain only newer reporting code."""
    if not re.fullmatch("[a-f0-9]{40}", revision):
        return False
    frozen = "fe5d0ec6f28ff06adbd3b985bd5f1b2a14cb9fea"
    return (
        revision == frozen
        or subprocess.run(
            [
                "git",
                "diff",
                "--quiet",
                frozen,
                revision,
                "--",
                "src/cli/pop_fm/exp_269.py",
                "src/nn/pop_fm/alpha/neural_population.py",
                "src/data/pop_fm/observed.py",
                "configs/experiments/exp_269.yaml",
            ],
            cwd=Path(__file__).resolve().parents[3],
            check=False,
        ).returncode
        == 0
    )


def verified(panel):
    """Require completed validation and all three locked seeds before scoring."""
    assert C["seeds"] == [17, 43, 89] and C["score_seed"] == 26900
    val = TRAIN / "val" / panel
    record = json.loads((val / "summary.json").read_text())
    assert (
        record["role"] == "val" and record["seeds"] == [17] and record["panel"] == panel
    )
    assert len(record["results"]) == 13 and record["basis"] == digest(
        TRAIN / panel / "metrics.npz"
    )
    assert record["code"] == digest(Path(__file__).with_name("score_269.py"))
    for name, r in record["results"].items():
        assert digest(val / (name + ".npz")) == r["sha256"]
    for seed in C["seeds"]:
        for d, frozen in jobs():
            path = file_for(panel, d, frozen, seed)
            rec = json.loads(path.with_suffix(".json").read_text())
            assert (
                rec["seed"] == seed
                and rec["sha256"] == digest(path)
                and same_training_source(rec["source"]["revision"])
                and len(rec["history"]) == 20
                and rec["best_epoch"] >= 1
            )
            if seed == 17:
                assert record["models"][path.stem] == rec["sha256"]
    return digest(val / "summary.json")


def cohort(panel):
    verified(panel)
    data, labels, genes, raw = read(panel, "test")
    idx = draw_groups(labels, panel, "test", C["score_seed"])
    assert len(idx) == PANELS[panel]
    ix = np.stack([u[:128] for u in idx.values()])
    info = {
        "counts": raw,
        "input_hash": hashlib.sha256(ix.tobytes()).hexdigest(),
        "conditions": list(idx),
        "panel": panel,
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    return data[ix], genes, info


def decode_gamma(model, z):
    y, p, info = model.recover(model.unpack(z))
    if not (
        np.isfinite(y).all()
        and np.isfinite(p).all()
        and (y >= 0).all()
        and (p >= 0).all()
        and abs(p.sum() - 1) < 1e-6
    ):
        raise ValueError("invalid decoded support")
    return y, p, info


class GammaControl:
    def __init__(self, genes):
        self.geo = GeometricMoments(genes=genes)
        self.log = []

    def __call__(self, x, draws):
        z = self.geo.flat(self.geo.encode(x))
        y, p, info = decode_gamma(self.geo, z)
        self.log.append(
            [
                int(info["rank"]),
                float(info["condition"]),
                float(p.min()),
                float(p.max()),
            ]
        )
        rows = np.stack(
            [
                y[np.random.default_rng(seed).choice(len(y), len(x), p=p)]
                for seed in draws
            ]
        )
        return {"gamma": (rows, None)}


def run(panel, device, workers):
    check = verified(panel)
    g = C["datasets"][panel]["genes"]
    control = GammaControl(g)
    result = score_panel(panel, "test", C["seeds"], OUT, device, workers, control)
    assert len(result) == 24 and len(control.log) == 3 * PANELS[panel]
    assert all(
        name + "_" + str(seed) in result for name in NAMES for seed in C["seeds"]
    )
    save_json(
        OUT / panel / "control.json",
        {"validation": check, "trace": control.log, "dimension": control.geo.size},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["score", "geometry", "stress", "triple", "summary"]
    )
    parser.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    for panel in args.panels:
        if args.action == "score":
            run(panel, args.device, args.workers)
        elif args.action == "summary":
            from src.evaluation.pop_fm.report_270 import report

            report(panel)
        else:
            from src.evaluation.pop_fm.checks_270 import checks

            checks(panel, args.action)


if __name__ == "__main__":
    main()
