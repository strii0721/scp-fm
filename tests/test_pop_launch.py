"""Separate Pop-FM daemon logs and PID files on a shared checkout."""

import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def test_launcher_isolates_concurrent_pop_fm_logs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for relative in ("scripts/_common.sh", "tasks/exp_001.sh", "configs/experiments/exp_001.yaml"):
        dest = tmp_path / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, dest)
    # Exercise the shell launcher only. Neither PyTorch nor a GPU is needed here.
    uv = tmp_path / ".local/bin/uv"
    uv.parent.mkdir(parents=True)
    uv.write_text('#!/usr/bin/env bash\nprintf "device=%s\\n" "$CUDA_VISIBLE_DEVICES"\n')
    uv.chmod(0o700)

    def launch(gpu):
        return subprocess.run(
            ["bash", "tasks/exp_001.sh", "--daemon", "--gpus", str(gpu)],
            cwd=tmp_path,
            env={**os.environ, "HOME": str(tmp_path)},
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout

    with ThreadPoolExecutor(max_workers=2) as pool:
        messages = list(pool.map(launch, [2, 4]))
    logs = sorted((tmp_path / "logs/exp_001/launches").glob("*/console.log"))
    assert len(logs) == 2
    for _ in range(200):
        if all(p.read_text() for p in logs):
            break
        time.sleep(0.01)
    assert sorted(p.read_text().strip() for p in logs) == ["device=2", "device=4"]
    for path in logs:
        pid = path.with_name("run.pid").read_text().strip()
        assert pid.isdigit()
        assert any(str(path) in msg and f"PID={pid} " in msg for msg in messages)


def test_job_table_uses_worker_log_and_run_markers(tmp_path):
    import csv
    import json

    import pytest

    from scripts.verify_pop_results import job_table

    logs, outputs = tmp_path / "logs", tmp_path / "outputs"
    (logs / "runs").mkdir(parents=True)
    (outputs / "summary").mkdir(parents=True)
    worker = outputs / "runs/B2_pop_17"
    worker.mkdir(parents=True)
    record = {
        "job": ["B2", 17, "pop"],
        "host": "one",
        "gpu": "2",
        "gpu_name": "test",
        "revision": "test",
        "started": 12.5,
    }
    (worker / "started.json").write_text(json.dumps(record))
    record.update(
        ended=14.0, fit={"epochs_completed": 9, "best": {"epoch": 7}, "weights_sha256": "abc"}
    )
    (outputs / "summary/training.json").write_text(json.dumps([record]))
    (logs / "console.log").write_bytes(b"\x00")
    log = logs / "runs/B2_pop_17.log"
    log.write_text("Finished ('B2', 17, 'pop')\n")
    job_table(outputs, logs)
    with (logs / "job_times.csv").open() as file:
        (row,) = csv.DictReader(file)
    assert row["elapsed_seconds"] == "1.5" and row["best_epoch"] == "7"
    log.write_text("incomplete")
    with pytest.raises(ValueError, match="worker log"):
        job_table(outputs, logs)
