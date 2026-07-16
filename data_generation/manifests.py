from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from data_generation.data import PairBundle, load_dill_payload


def _file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit_hash(cwd: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return completed.stdout.strip() or None


def _coerce_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _coerce_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_coerce_jsonable(item) for item in value]
    return value


def _pair_axis_summary(pair_dill: Path, *, channel_start: int, channel_stop: int) -> dict[str, Any]:
    payload = load_dill_payload(pair_dill)
    if not isinstance(payload, dict) or not payload:
        return {
            "axis_kind": None,
            "channel_start": int(channel_start),
            "channel_stop": int(channel_stop),
            "axis_available": False,
        }
    _, (real_spec, _) = next(iter(sorted(payload.items(), key=lambda item: item[0])))
    energy_level = getattr(real_spec, "energy_level", None)
    if energy_level is None or "Energy" not in energy_level.columns:
        return {
            "axis_kind": None,
            "channel_start": int(channel_start),
            "channel_stop": int(channel_stop),
            "axis_available": False,
        }
    axis = np.asarray(energy_level["Energy"], dtype=np.float64)
    window = axis[int(channel_start) : int(channel_stop) + 1]
    if window.size == 0:
        return {
            "axis_kind": "Energy",
            "channel_start": int(channel_start),
            "channel_stop": int(channel_stop),
            "axis_available": False,
        }
    diffs = np.diff(window)
    return {
        "axis_kind": "Energy",
        "channel_start": int(channel_start),
        "channel_stop": int(channel_stop),
        "axis_available": True,
        "axis_min": float(window[0]),
        "axis_max": float(window[-1]),
        "axis_step_median": float(np.median(diffs)) if diffs.size else None,
        "axis_num_points": int(window.shape[0]),
    }


def _pair_integrity_summary(pair_dill: Path, *, channel_start: int, channel_stop: int) -> dict[str, Any]:
    payload = load_dill_payload(pair_dill)
    if not isinstance(payload, dict):
        return {
            "n_pairs_checked": 0,
            "same_axis_pairs": 0,
            "axis_mismatch_pairs": [],
            "nan_or_inf_pairs": [],
        }
    axis_mismatch_pairs: list[str] = []
    nan_or_inf_pairs: list[str] = []
    same_axis_pairs = 0
    for pair_id, pair in sorted(payload.items()):
        if not isinstance(pair, tuple) or len(pair) != 2:
            axis_mismatch_pairs.append(str(pair_id))
            continue
        real_spec, sim_spec = pair
        real_energy = getattr(real_spec, "energy_level", None)
        sim_energy = getattr(sim_spec, "energy_level", None)
        real_axis = None
        sim_axis = None
        if real_energy is not None and "Energy" in real_energy.columns:
            real_axis = np.asarray(real_energy["Energy"], dtype=np.float64)[int(channel_start) : int(channel_stop) + 1]
        if sim_energy is not None and "Energy" in sim_energy.columns:
            sim_axis = np.asarray(sim_energy["Energy"], dtype=np.float64)[int(channel_start) : int(channel_stop) + 1]
        if real_axis is not None and sim_axis is not None and real_axis.shape == sim_axis.shape and np.allclose(real_axis, sim_axis):
            same_axis_pairs += 1
        elif real_axis is not None and sim_axis is not None:
            axis_mismatch_pairs.append(str(pair_id))

        for spec in (real_spec, sim_spec):
            energy_level = getattr(spec, "energy_level", None)
            if energy_level is None:
                nan_or_inf_pairs.append(str(pair_id))
                break
            column = "Normalized Counts" if "Normalized Counts" in energy_level.columns else "Counts"
            if column not in energy_level.columns:
                nan_or_inf_pairs.append(str(pair_id))
                break
            values = np.asarray(energy_level[column], dtype=np.float64)[int(channel_start) : int(channel_stop) + 1]
            if not np.all(np.isfinite(values)):
                nan_or_inf_pairs.append(str(pair_id))
                break
    return {
        "n_pairs_checked": len(payload),
        "same_axis_pairs": same_axis_pairs,
        "axis_mismatch_pairs": axis_mismatch_pairs[:20],
        "axis_mismatch_count": len(axis_mismatch_pairs),
        "nan_or_inf_pairs": nan_or_inf_pairs[:20],
        "nan_or_inf_count": len(nan_or_inf_pairs),
    }


def build_pair_dataset_manifest(
    *,
    pair_dill: Path,
    pair_bundle: PairBundle,
    channel_start: int,
    channel_stop: int,
    counts_length: int,
    input_scaling_mode: str,
    conditioning_mode: str,
    feature_set: str | None,
    target_representation: str | None,
    excluded_pair_ids: list[str] | tuple[str, ...] | None = None,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    excluded = [str(pair_id) for pair_id in (excluded_pair_ids or [])]
    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "pair_dill": str(pair_dill),
        "pair_dill_sha256": _file_sha256(pair_dill),
        "git_commit_hash": _git_commit_hash(Path(__file__).resolve().parents[1]),
        "n_pairs": len(pair_bundle),
        "pair_ids": list(pair_bundle.pair_ids),
        "pair_rows": [
            {
                "pair_id": pair_id,
                "real_name": real_name,
                "simulated_name": simulated_name,
            }
            for pair_id, real_name, simulated_name in zip(
                pair_bundle.pair_ids,
                pair_bundle.real_names,
                pair_bundle.simulated_names,
                strict=False,
            )
        ],
        "channel_start": int(channel_start),
        "channel_stop": int(channel_stop),
        "channel_count": int(counts_length),
        "dtype": str(pair_bundle.simulated_counts_log1p.dtype),
        "scale": "log1p(normalized_counts)",
        "target_definition": "delta = real_log1p(normalized_counts) - simulated_log1p(normalized_counts)",
        "input_scaling_mode": str(input_scaling_mode),
        "conditioning_mode": str(conditioning_mode),
        "feature_set": feature_set,
        "target_representation": target_representation,
        "excluded_pair_ids": excluded,
        "excluded_pair_count": len(excluded),
        "axis_summary": _pair_axis_summary(
            pair_dill,
            channel_start=channel_start,
            channel_stop=channel_stop,
        ),
        "integrity_summary": _pair_integrity_summary(
            pair_dill,
            channel_start=channel_start,
            channel_stop=channel_stop,
        ),
    }
    if extras:
        manifest.update(_coerce_jsonable(extras))
    hashable = dict(manifest)
    hashable.pop("created_at_utc", None)
    manifest["dataset_release_hash"] = hashlib.sha256(
        json.dumps(_coerce_jsonable(hashable), sort_keys=True).encode("utf-8")
    ).hexdigest()
    return manifest


def write_pair_dataset_manifest(path: Path, manifest: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_coerce_jsonable(manifest), handle, indent=2, sort_keys=True)
    return path
