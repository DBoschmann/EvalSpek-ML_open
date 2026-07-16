from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from regression.data_pipeline.exports.records import CanonicalSampleRecord, validate_record
from regression.utils.io import read_json, read_jsonl, write_json, write_jsonl


EXPORT_VERSION = "v1"
ARRAY_FILE_NAME = "arrays.npz"
METADATA_FILE_NAME = "records.jsonl"
MANIFEST_FILE_NAME = "manifest.json"


@dataclass
class ExportBundle:
    bundle_dir: Path
    manifest: dict[str, Any]
    metadata_rows: list[dict[str, Any]]
    arrays: dict[str, np.ndarray]

    def __len__(self) -> int:
        return len(self.metadata_rows)

    def materialize_record(self, index: int) -> CanonicalSampleRecord:
        metadata = dict(self.metadata_rows[index])
        return {
            "sample_id": metadata["sample_id"],
            "pair_id": metadata.get("pair_id"),
            "source": metadata["source"],
            "stage": metadata.get("stage"),
            "counts": self.arrays["counts"][index],
            "counts_log1p": self.arrays["counts_log1p"][index],
            "peak_features": self.arrays["peak_features"][index] if self.arrays["peak_features"].shape[1] else None,
            "peak_regions": self.arrays["peak_regions"][index] if self.arrays["peak_regions"].shape[1] else None,
            "composition": self.arrays["composition"][index],
            "composition_sigma": self.arrays["composition_sigma"][index] if self.arrays["composition_sigma"].shape[1] else None,
            "metadata": metadata["metadata"],
        }


def _infer_optional_width(records: list[CanonicalSampleRecord], key: str) -> int:
    widths = [
        int(np.asarray(record[key]).reshape(-1).shape[0])
        for record in records
        if record[key] is not None
    ]
    return max(widths, default=0)


def _stack_required_vectors(records: list[CanonicalSampleRecord], key: str) -> np.ndarray:
    return np.stack([np.asarray(record[key], dtype=np.float64).reshape(-1) for record in records], axis=0)


def _stack_optional_vectors(records: list[CanonicalSampleRecord], key: str, *, dtype: np.dtype = np.float64) -> np.ndarray:
    width = _infer_optional_width(records, key)
    array = np.zeros((len(records), width), dtype=dtype)
    if width == 0:
        return array

    for index, record in enumerate(records):
        value = record[key]
        if value is None:
            continue
        flat = np.asarray(value, dtype=dtype).reshape(-1)
        array[index, : flat.shape[0]] = flat
    return array


def _metadata_rows(records: list[CanonicalSampleRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        rows.append(
            {
                "sample_id": record["sample_id"],
                "pair_id": record["pair_id"],
                "source": record["source"],
                "stage": record["stage"],
                "metadata": record["metadata"],
            }
        )
    return rows


def write_export_bundle(
    bundle_dir: Path,
    records: list[CanonicalSampleRecord],
    *,
    dataset_name: str,
    manifest_extras: dict[str, Any] | None = None,
) -> ExportBundle:
    if not records:
        raise ValueError("At least one record is required to write an export bundle.")
    for record in records:
        validate_record(record)

    bundle_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "counts": _stack_required_vectors(records, "counts"),
        "counts_log1p": _stack_required_vectors(records, "counts_log1p"),
        "composition": _stack_required_vectors(records, "composition"),
        "composition_sigma": _stack_optional_vectors(records, "composition_sigma"),
        "peak_features": _stack_optional_vectors(records, "peak_features"),
        "peak_regions": _stack_optional_vectors(records, "peak_regions", dtype=np.float32),
    }
    np.savez_compressed(bundle_dir / ARRAY_FILE_NAME, **arrays)

    metadata_rows = _metadata_rows(records)
    write_jsonl(bundle_dir / METADATA_FILE_NAME, metadata_rows)

    manifest = {
        "dataset_name": dataset_name,
        "export_version": EXPORT_VERSION,
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "num_samples": len(records),
        "source_counts": {
            source: sum(1 for row in metadata_rows if row["source"] == source)
            for source in sorted({row["source"] for row in metadata_rows})
        },
        "array_shapes": {key: list(value.shape) for key, value in arrays.items()},
    }
    if manifest_extras:
        manifest.update(manifest_extras)
    write_json(bundle_dir / MANIFEST_FILE_NAME, manifest)
    return ExportBundle(bundle_dir=bundle_dir, manifest=manifest, metadata_rows=metadata_rows, arrays=arrays)


def load_export_bundle(bundle_dir: Path) -> ExportBundle:
    metadata_rows = read_jsonl(bundle_dir / METADATA_FILE_NAME)
    raw = np.load(bundle_dir / ARRAY_FILE_NAME, allow_pickle=False)
    arrays = {key: raw[key] for key in raw.files}
    manifest = read_json(bundle_dir / MANIFEST_FILE_NAME)
    return ExportBundle(bundle_dir=bundle_dir, manifest=manifest, metadata_rows=metadata_rows, arrays=arrays)


def update_pair_ids(bundle_dir: Path, pair_ids: dict[str, str]) -> None:
    rows = read_jsonl(bundle_dir / METADATA_FILE_NAME)
    changed = 0
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in pair_ids:
            row["pair_id"] = pair_ids[sample_id]
            changed += 1
    write_jsonl(bundle_dir / METADATA_FILE_NAME, rows)

    manifest = read_json(bundle_dir / MANIFEST_FILE_NAME)
    manifest["paired_samples"] = changed
    write_json(bundle_dir / MANIFEST_FILE_NAME, manifest)
