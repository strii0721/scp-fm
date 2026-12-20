"""Record static properties of configured compute nodes or inspect their current availability."""

import argparse
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

PROBE = """
set -eu
if test -d /sketch; then
    df -B1 --output=target,size,avail /sketch | tail -1
    if test -w "/sketch/$(id -un)" || { test ! -e "/sketch/$(id -un)" && test -w /sketch; }; then
        echo yes
    else
        echo no
    fi
else
    echo absent 0 0
    echo no
fi
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits
"""


def inspect(host):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*-host", host):
        raise ValueError("Expected a configured compute host alias")
    cmd = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "UpdateHostKeys=no",
        host,
        "bash -s",
    ]
    result = subprocess.run(cmd, input=PROBE, text=True, capture_output=True, timeout=30, check=True)
    storage, writable, *lines = result.stdout.strip().splitlines()
    mount, capacity, free = storage.split()
    cards = {}
    usage = []
    for line in lines:
        idx, name, cc, mb, used, util = map(str.strip, line.split(","))
        cards.setdefault((name, cc, int(mb)), []).append(int(idx))
        usage.append({"index": int(idx), "used_mib": int(used), "gpu_percent": int(util)})
    static = {
        "sketch_mount": mount,
        "sketch_writable": writable == "yes",
        "sketch_volume_gib": int(capacity) // (2**30) if mount == "/sketch" else None,
        "gpu_count": len(lines),
        "gpus": [
            {"indices": indices, "model": model, "compute_capability": cc, "memory_mib": mb}
            for (model, cc, mb), indices in cards.items()
        ],
    }
    return host, static, {"sketch_free_gib": int(free) // (2**30), "gpus": usage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="show usage instead of writing a snapshot")
    parser.add_argument("hosts", nargs="*")
    args = parser.parse_args()
    output = ROOT / "resources/cluster_nodes.yaml"
    if args.hosts:
        aliases = args.hosts
    else:
        aliases = list(yaml.safe_load(output.read_text())["nodes"])
    with ThreadPoolExecutor(max_workers=4) as workers:
        values = list(workers.map(inspect, sorted(set(aliases))))
    if args.live:
        for host, _, status in values:
            print(host, status)
        return
    snapshot = {
        "recorded_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "nodes": {host: info for host, info, _ in values},
    }
    output.write_text(yaml.safe_dump(snapshot, sort_keys=False))
    print(f"Recorded {len(values)} nodes in {output}")


if __name__ == "__main__":
    main()
