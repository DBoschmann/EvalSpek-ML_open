from __future__ import annotations

from datetime import UTC, datetime
import json
import pickle
from pathlib import Path
from typing import Any

from data_generation.data import load_dill_payload, load_spectrum_collection
from data_generation.manifests import build_pair_dataset_manifest
from regression.data_pipeline.adapters import spectrum_to_record


REGRESSION_EXPORTS_DIR = Path("data/processed/regression_exports")


def _pair_maps(pair_dill: Path | None) -> tuple[dict[str, str], dict[str, str]]:
    if pair_dill is None:
        return {}, {}
    payload = load_dill_payload(pair_dill)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict in {pair_dill}, got {type(payload)!r}")
    real_map: dict[str, str] = {}
    simulated_map: dict[str, str] = {}
    for pair_id, (real_spec, sim_spec) in payload.items():
        real_map[str(getattr(real_spec, "name", pair_id))] = str(pair_id)
        simulated_map[str(getattr(sim_spec, "name", f"{pair_id}sim"))] = str(pair_id)
    return real_map, simulated_map


def _records_from_dill(
    dill_path: Path,
    *,
    source: str,
    pair_name_map: dict[str, str],
    counts_length: int = 16384,
    peak_top_k: int = 32,
) -> list[dict[str, object]]:
    spectra = load_spectrum_collection(dill_path)
    records: list[dict[str, object]] = []
    for spec in spectra:
        record = spectrum_to_record(spec, source=source, counts_length=counts_length, peak_top_k=peak_top_k)
        sample_name = str(getattr(spec, "name", record["sample_id"].split("::", 1)[-1]))
        record["pair_id"] = pair_name_map.get(sample_name)
        record["metadata"]["origin_dill"] = str(dill_path)
        if source == "improved_simulated":
            record["metadata"]["correction_source"] = getattr(spec, "correction_source", None)
            record["metadata"]["correction_kind"] = getattr(spec, "correction_kind", None)
        records.append(record)
    return records


def _write_pickle(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def _dataset_manifest(records: list[dict[str, object]], *, source: str, file_path: Path, stage: int | None = None) -> dict[str, object]:
    counts_dtype = None
    channel_count = None
    if records:
        counts_array = records[0]["counts"]
        counts_dtype = str(getattr(counts_array, "dtype", type(counts_array)))
        channel_count = int(len(counts_array))
    return {
        "path": str(file_path),
        "source": source,
        "stage": stage,
        "sample_count": len(records),
        "counts_dtype": counts_dtype,
        "channel_count": channel_count,
        "feature_availability": {
            "peak_features": any(record["peak_features"] is not None for record in records),
            "peak_regions": any(record["peak_regions"] is not None for record in records),
            "composition_sigma": any(record["composition_sigma"] is not None for record in records),
        },
        "pair_coverage": int(sum(record["pair_id"] is not None for record in records)),
    }


def export_regression_datasets(
    *,
    real_dill: Path,
    simulated_dill: Path,
    improved_simulated_dill: Path | None = None,
    pair_dill: Path | None = None,
    output_dir: Path = REGRESSION_EXPORTS_DIR,
    synthetic_stage_dills: dict[int, Path] | None = None,
    generation_model_used: str | None = None,
    correction_model_used: str | None = None,
    gating_decision: dict[str, object] | None = None,
    counts_length: int = 16384,
    peak_top_k: int = 32,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    real_map, simulated_map = _pair_maps(pair_dill)

    dataset_entries: dict[str, dict[str, object]] = {}

    real_records = _records_from_dill(
        real_dill,
        source="real",
        pair_name_map=real_map,
        counts_length=counts_length,
        peak_top_k=peak_top_k,
    )
    real_path = _write_pickle(output_dir / "real_dataset.pkl", real_records)
    dataset_entries["real_dataset"] = _dataset_manifest(real_records, source="real", file_path=real_path)

    simulated_records = _records_from_dill(
        simulated_dill,
        source="simulated",
        pair_name_map=simulated_map,
        counts_length=counts_length,
        peak_top_k=peak_top_k,
    )
    simulated_path = _write_pickle(output_dir / "simulated_dataset.pkl", simulated_records)
    dataset_entries["simulated_dataset"] = _dataset_manifest(simulated_records, source="simulated", file_path=simulated_path)

    if improved_simulated_dill is not None:
        improved_records = _records_from_dill(
            improved_simulated_dill,
            source="improved_simulated",
            pair_name_map=simulated_map,
            counts_length=counts_length,
            peak_top_k=peak_top_k,
        )
        improved_path = _write_pickle(output_dir / "improved_simulated_dataset.pkl", improved_records)
        dataset_entries["improved_simulated_dataset"] = _dataset_manifest(
            improved_records,
            source="improved_simulated",
            file_path=improved_path,
        )

    if synthetic_stage_dills:
        for stage_id, stage_dill in sorted(synthetic_stage_dills.items()):
            stage_records = _records_from_dill(
                stage_dill,
                source="synthetic",
                pair_name_map={},
                counts_length=counts_length,
                peak_top_k=peak_top_k,
            )
            stage_path = _write_pickle(output_dir / f"synthetic_stage_{stage_id}.pkl", stage_records)
            dataset_entries[f"synthetic_stage_{stage_id}"] = _dataset_manifest(
                stage_records,
                source="synthetic",
                file_path=stage_path,
                stage=int(stage_id),
            )

    pair_dataset_manifest = None
    if pair_dill is not None:
        from data_generation.data import load_pair_bundle

        pair_bundle = load_pair_bundle(
            pair_dill,
            counts_length=counts_length,
            channel_start=0,
            channel_stop=counts_length - 1,
        )
        pair_dataset_manifest = build_pair_dataset_manifest(
            pair_dill=pair_dill,
            pair_bundle=pair_bundle,
            channel_start=0,
            channel_stop=counts_length - 1,
            counts_length=counts_length,
            input_scaling_mode="not_applicable_export_only",
            conditioning_mode="not_applicable_export_only",
            feature_set=None,
            target_representation=None,
            excluded_pair_ids=[],
            extras={
                "manifest_role": "regression_export_reference",
            },
        )

    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "export_version": "v2",
        "channel_start": 0,
        "channel_stop": counts_length - 1,
        "channel_count": counts_length,
        "datasets": dataset_entries,
        "generation_model_used": generation_model_used,
        "correction_model_used": correction_model_used,
        "gating_decision": gating_decision,
        "pair_dataset_manifest": pair_dataset_manifest,
    }
    manifest_path = output_dir / "final_dataset_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    return manifest_path
