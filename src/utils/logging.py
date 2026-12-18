"""Lightweight structured logger with immediate disk flushing and JSONL metric tracking."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any


class _FlushingFileHandler(logging.FileHandler):
    """Append-mode file handler that flushes immediately on every log record."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def setup_logger(name: str = "scp_fm", log_file: str | Path | None = None) -> logging.Logger:
    """Create or return a configured logger with clean timestamps and immediate file flush."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Clear existing handlers so repeated invocations in tests or pipelines do not duplicate lines.
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = _FlushingFileHandler(log_path, mode="a", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


def append_jsonl(path: str | Path, record: dict[str, Any]) -> Path:
    """Append a single JSON-encoded metric record and fsync immediately."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return target
