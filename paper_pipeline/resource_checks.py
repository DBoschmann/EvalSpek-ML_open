from __future__ import annotations

import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping


BYTES_PER_GIB = 1024.0**3


def bytes_to_gib(value: int | float) -> float:
    return float(value) / BYTES_PER_GIB


def existing_disk_path(path: Path) -> Path:
    candidate = path.resolve()
    if path.suffix:
        candidate = candidate.parent
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            raise FileNotFoundError(f"No existing parent directory found for disk check path: {path}")
        candidate = parent
    return candidate


def memory_snapshot() -> dict[str, Any]:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values_kib: dict[str, float] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            key, separator, rest = line.partition(":")
            if not separator:
                continue
            fields = rest.strip().split()
            if fields:
                values_kib[key] = float(fields[0])
        total_kib = values_kib.get("MemTotal")
        available_kib = values_kib.get("MemAvailable")
        if total_kib is not None and available_kib is not None:
            return {
                "source": "/proc/meminfo",
                "total_gib": total_kib / (1024.0**2),
                "available_gib": available_kib / (1024.0**2),
            }

    page_size = os.sysconf("SC_PAGE_SIZE")
    total_pages = os.sysconf("SC_PHYS_PAGES")
    available_pages = os.sysconf("SC_AVPHYS_PAGES")
    return {
        "source": "os.sysconf",
        "total_gib": bytes_to_gib(page_size * total_pages),
        "available_gib": bytes_to_gib(page_size * available_pages),
    }


def build_resource_preflight(
    *,
    output_paths: Mapping[str, Path],
    min_free_disk_gb: float,
    min_available_ram_gb: float,
) -> dict[str, Any]:
    failures: list[str] = []
    disk_checks: list[dict[str, Any]] = []
    min_free_disk_gib = float(min_free_disk_gb)
    min_available_ram_gib = float(min_available_ram_gb)

    for label, path in sorted(output_paths.items()):
        checked_path = existing_disk_path(path)
        usage = shutil.disk_usage(checked_path)
        free_gib = bytes_to_gib(usage.free)
        total_gib = bytes_to_gib(usage.total)
        passed = free_gib >= min_free_disk_gib
        if not passed:
            failures.append(
                f"{label} has {free_gib:.2f} GiB free at {checked_path}, "
                f"below required {min_free_disk_gib:.2f} GiB"
            )
        disk_checks.append(
            {
                "label": label,
                "requested_path": str(path),
                "checked_path": str(checked_path),
                "total_gib": total_gib,
                "free_gib": free_gib,
                "required_free_gib": min_free_disk_gib,
                "passed": passed,
            }
        )

    memory = memory_snapshot()
    memory_available_gib = float(memory["available_gib"])
    memory_passed = memory_available_gib >= min_available_ram_gib
    if not memory_passed:
        failures.append(
            f"system RAM has {memory_available_gib:.2f} GiB available, "
            f"below required {min_available_ram_gib:.2f} GiB"
        )

    return {
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "status": "failed" if failures else "passed",
        "minimums": {
            "free_disk_gib": min_free_disk_gib,
            "available_ram_gib": min_available_ram_gib,
        },
        "memory": {
            **memory,
            "required_available_gib": min_available_ram_gib,
            "passed": memory_passed,
        },
        "disk": disk_checks,
        "failures": failures,
    }


def require_resource_preflight(
    *,
    output_paths: Mapping[str, Path],
    min_free_disk_gb: float,
    min_available_ram_gb: float,
) -> dict[str, Any]:
    payload = build_resource_preflight(
        output_paths=output_paths,
        min_free_disk_gb=min_free_disk_gb,
        min_available_ram_gb=min_available_ram_gb,
    )
    if payload["status"] != "passed":
        details = "; ".join(str(item) for item in payload["failures"])
        raise RuntimeError(f"Resource preflight failed before starting workflow: {details}")
    return payload
