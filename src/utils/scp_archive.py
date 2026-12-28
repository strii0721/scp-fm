"""Preserve the original Norman run IDs when relocating SCP-FM EXP_001."""

from pathlib import Path


def relocated(spec):
    """Only map known historical paths, never model or dataset parameters."""
    paths = spec["runtime"]
    if paths.get("exp_name") != "exp_079":
        return spec
    old = dict(
        exp_name="exp_079",
        output_root="outputs",
        log_root="logs",
        reference="resources/exp_079_norman.json",
    )
    if any(paths.get(k) != v for k, v in old.items()):
        return spec
    return {
        **spec,
        "runtime": dict(
            paths,
            exp_name="exp_001",
            output_root="outputs/scp_fm",
            log_root="logs/scp_fm",
            reference="resources/scp_fm/exp_001_norman.json",
        ),
    }


def reference_path(spec):
    return Path(relocated(spec)["runtime"]["reference"])
