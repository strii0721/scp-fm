"""Run the preregistered test exactly once per seed, after calibration and audit."""

import argparse
import json
import time
import subprocess
import socket

import numpy as np
import torch

from .data import N, SHARED, BASE, ROUNDS, SEEDS, Data, keyed, write_json, sha
from .codec import Codec
from .sampling import Block, Records
from .metrics import score, m1_pairs, m1_dispersion


def concat(lst):
    return {key: torch.cat([x[key] for x in lst]) for key in lst[0]}


def identities():
    from pathlib import Path

    here = Path(__file__).parent
    return dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        panels=sha(SHARED / "panel" / "summary.json"),
        directions=sha(SHARED / "panel" / "directions.npy"),
        calibration=sha(SHARED / "calibration" / "status.json"),
        data=sha(SHARED / "design.json"),
        code={file.name: sha(file) for file in sorted(here.glob("*.py"))},
    )


def freeze(exp):
    root = BASE / "outputs" / f"exp_{exp}"
    path = root / "freeze.json"
    if path.exists():
        raise FileExistsError("Version is frozen")
    ident = identities()
    calib = json.loads((SHARED / "calibration" / "status.json").read_text())
    assert len(calib["valid"]) == 6
    for s in SEEDS:
        sub = root / f"seed{s}"
        audit = json.loads((sub / "audit.json").read_text())
        assert (
            audit["commit"] == ident["commit"]
            and audit["calibration"] == ident["calibration"]
        )
        assert audit["panels"] == ident["panels"] and audit["trace"]["failures"] == 0
        assert audit["seed"] == s and audit["exp"] == exp
        assert audit["passed"] or (exp == 274 and max(audit["checks"].values()) <= 1e-5)
        if exp in [271, 272]:
            assert sha(sub / "model.pt") == audit["trace"]["model_hash"]
        assert not (sub / "test").exists()
        ident[str(s)] = sha(sub / "audit.json")
    ident.update(
        arch_experiment=exp,
        seed_list=list(SEEDS),
        rounds=ROUNDS,
        sample_seed=12121,
        input_n=N,
        bootstrap=10000,
        minimum_cells=256,
        margin=[0.8, 1.2],
        calibration_flags=calib["valid"],
        formal_decode=exp != 274,
        when=time.time(),
    )
    write_json(path, ident)
    print("frozen", exp, ident["commit"], flush=True)


def verify(exp, seed):
    root = BASE / "outputs" / f"exp_{exp}"
    ident = json.loads((root / "freeze.json").read_text())
    for key, v in identities().items():
        if ident[key] != v:
            raise ValueError(f"Frozen inputs have changed: {key}")
    assert ident[str(seed)] == sha(root / f"seed{seed}" / "audit.json")
    return root


def control(db, model):
    values = []
    for b in db.bgs:
        for r in range(2):
            w = db.schedule(b, ["reserved"], r)
            raw = []
            for i in range(0, ROUNDS, 5):
                codes = {
                    k: model.encode(torch.from_numpy(db.x[ids[i : i + 5, 0]]).cuda())
                    for k, ids in w.items()
                    if k.startswith("w")
                }
                part = m1_dispersion(codes)
                raw.append(torch.stack([part["W64"], part["W128"]], 1))
            values.append(torch.cat(raw))
    values = torch.stack(values).cpu().numpy()
    np.savez_compressed(model.out / "control.npz", values=values, bgs=db.bgs)
    u = values.mean((0, 1))
    return dict(W64=float(u[0]), W128=float(u[1]), pools=len(values))


def evaluate_round(block, model, t, chunk):
    xfeatures = []
    yfeatures = []
    ycodes = []
    pcodes = []
    generated = []
    fluctuations = []
    b = block.b
    for r in range(2):
        noise = keyed("decoder", model.seed, b, r, t)
        d = block.exposure(r, t) if model.exp == 271 else None
        fx, fy, py, px, fg, ww = [], [], [], [], [], []
        for a in range(0, block.k, chunk):
            cut = slice(a, a + chunk)
            y = block.get(r, t, "Y", cut)
            py.append(model.encode(y))
            fy.append(block.f(y))
            x = block.get(r, t, "X", cut)
            code = model.encode(x)
            px.append(code)
            fx.append(block.f(x))
            # Diagnostic allocation access is explicit and confined to delta.
            output = model.decode(code, N, noise, d, x if model.exp == 274 else None)
            fg.append(block.f(output))
            del x, y, output
            sample = {
                k: model.encode(block.get(r, t, k, cut))
                for k in ["w64_0", "w64_1", "w128_0", "w128_1"]
            }
            ww.append(m1_dispersion(sample))
            del sample
        xfeatures.append(concat(fx))
        yfeatures.append(concat(fy))
        ycodes.append(torch.cat(py))
        pcodes.append(torch.cat(px))
        generated.append(concat(fg))
        fluctuations.append(concat(ww))
    for r in range(2):
        z = concat(
            [
                block.f(block.get(r, t, "Z", slice(i, i + chunk)))
                for i in range(0, block.k, chunk)
            ]
        )
        single, pairs = score(
            xfeatures[r], yfeatures[r], z, generated[r], yfeatures[1 - r]
        )
        single.update(fluctuations[r])
        pairs.update(m1_pairs(pcodes[r], ycodes[1 - r]))
        yield single, pairs


@torch.no_grad()
def run(exp, seed):
    started = time.time()
    root = verify(exp, seed)
    db = Data()
    torch.manual_seed(seed)
    model = Codec(exp, seed)
    path = model.out
    if (path / "run.json").exists() or (path / "failure.json").exists():
        raise RuntimeError("This test was already executed or recorded an error.")
    # Prevent concurrent use of the same held-out seed.
    lock = path / "test.lock"
    with lock.open("x") as f:
        f.write(f"{socket.gethostname()} {started}\n")
    chunk = 6
    info = dict(
        exp=exp,
        seed=seed,
        finished=False,
        commit=identities()["commit"],
        hostname=socket.gethostname(),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        chunk=chunk,
        started=started,
        freeze=sha(root / "freeze.json"),
    )
    try:
        info["control"] = control(db, model)
        for b in db.groups["test"]:
            block = Block(db, "test", b)
            rec = Records()
            for t in range(ROUNDS):
                for s, p in evaluate_round(block, model, t, chunk):
                    rec.add(s, p)
            rec.save(path / "test", block, seed)
            print(
                "completed",
                exp,
                seed,
                b,
                block.k,
                model.audit["requests"],
                round(time.time() - started, 1),
                flush=True,
            )
            del block, rec
        assert model.audit["requests"] == 2 * ROUNDS * sum(
            len(x) for x in db.groups["test"].values()
        )
        info.update(
            finished=True,
            trace=model.trace(),
            elapsed=time.time() - started,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        write_json(path / "run.json", info)
        print("done", info, flush=True)
    except Exception as exc:
        info.update(trace=model.trace(), elapsed=time.time() - started, error=str(exc))
        write_json(path / "failure.json", info)
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("exp", type=int, choices=range(271, 275))
    p.add_argument("action", choices=["freeze", "test"])
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    args = p.parse_args()
    if args.action == "freeze":
        freeze(args.exp)
    else:
        for seed in args.seeds:
            run(args.exp, seed)
