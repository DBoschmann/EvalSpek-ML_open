from __future__ import annotations

from pathlib import Path
from typing import Any

from regression.utils.io import read_json, write_json


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    write_json(path, payload)


def read_manifest(path: Path) -> dict[str, Any]:
    return read_json(path)
