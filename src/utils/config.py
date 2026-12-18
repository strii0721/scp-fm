"""YAML config loader with _base_ inheritance and dot-path CLI overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _load_yaml_recursive(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    visited = set() if seen is None else set(seen)
    if resolved in visited:
        raise ValueError(f"Circular _base_ config reference detected: {resolved}")
    visited.add(resolved)

    with resolved.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must be a mapping: {resolved}")

    bases = raw.pop("_base_", None)
    merged: dict[str, Any] = {}
    if bases is not None:
        base_list = [bases] if isinstance(bases, str) else list(bases)
        for rel in base_list:
            base_path = (resolved.parent / rel).resolve()
            merged = deep_merge(merged, _load_yaml_recursive(base_path, visited))
    return deep_merge(merged, raw)


def _parse_scalar(raw_val: str) -> Any:
    """Parse CLI value string via YAML semantics so ints/floats/bools/lists work cleanly."""
    if raw_val == "":
        return ""
    parsed = yaml.safe_load(raw_val)
    return parsed


def set_by_dotpath(cfg: dict[str, Any], dotpath: str, value: Any) -> None:
    """Assign a nested dictionary entry using dot notation (e.g. ``model.latent_dim``)."""
    parts = [p for p in dotpath.split(".") if p]
    if not parts:
        raise ValueError(f"Invalid empty override key: {dotpath!r}")
    cur: dict[str, Any] = cfg
    for part in parts[:-1]:
        nxt = cur.get(part)
        if nxt is None:
            nxt = {}
            cur[part] = nxt
        elif not isinstance(nxt, dict):
            raise ValueError(
                f"Cannot set nested key {dotpath!r}: {part!r} is already non-dict ({type(nxt).__name__})"
            )
        cur = nxt
    cur[parts[-1]] = value


def apply_dot_overrides(cfg: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply CLI flag overrides such as ``--model.latent_dim=256`` or ``--gpus 2``."""
    out = copy.deepcopy(cfg)
    i = 0
    while i < len(overrides):
        token = overrides[i]
        if not token.startswith("--"):
            raise ValueError(f"Unexpected positional override token: {token!r}")
        body = token[2:]
        if "=" in body:
            key, val_str = body.split("=", 1)
            set_by_dotpath(out, key, _parse_scalar(val_str))
            i += 1
        elif body == "dry-run":
            set_by_dotpath(out, "runtime.dry_run", True)
            i += 1
        else:
            if i + 1 >= len(overrides) or overrides[i + 1].startswith("--"):
                set_by_dotpath(out, body, True)
                i += 1
            else:
                set_by_dotpath(out, body, _parse_scalar(overrides[i + 1]))
                i += 2
    return out


def load_config(config_path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load YAML config with ``_base_`` resolution and optional CLI overrides."""
    cfg = _load_yaml_recursive(Path(config_path))
    if overrides:
        cfg = apply_dot_overrides(cfg, overrides)
    return cfg


def save_effective_config(cfg: dict[str, Any], output_path: str | Path) -> Path:
    """Persist the fully resolved configuration to YAML for reproducibility."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return target


def resolve_exp_dirs(cfg: dict[str, Any]) -> tuple[str, Path, Path]:
    """Resolve and create ``outputs/<exp_name>`` and ``logs/<exp_name>`` directories."""
    rt = cfg.get("runtime", {})
    exp_name = str(rt.get("exp_name", "default")).strip().lower()
    if not exp_name:
        raise ValueError("runtime.exp_name must not be empty")

    output_dir = Path(rt["output_dir"]) if rt.get("output_dir") else Path(rt.get("output_root", "outputs")) / exp_name
    log_dir = Path(rt["log_dir"]) if rt.get("log_dir") else Path(rt.get("log_root", "logs")) / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    return exp_name, output_dir, log_dir
