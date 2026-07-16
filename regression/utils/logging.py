from __future__ import annotations

from pathlib import Path
from typing import Any

from .io import write_json


def write_run_metadata(path: Path, *, config: dict[str, Any], metrics: dict[str, Any], extras: dict[str, Any] | None = None) -> None:
    payload = {
        "config": config,
        "metrics": metrics,
        "extras": extras or {},
    }
    write_json(path, payload)
