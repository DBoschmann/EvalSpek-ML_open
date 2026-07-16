from __future__ import annotations

from pathlib import Path
from regression.data_pipeline.adapters import dill_spectra_to_records, synthetic_npz_to_records
from regression.data_pipeline.exports.writer import update_pair_ids, write_export_bundle
from regression.data_pipeline.pairing import build_pairs_from_bundles
from regression.data.dataset_registry import DatasetRegistry
from regression.data.dataset_specs import DatasetSpec
from regression.utils.config import ExportConfig, PairingConfig
from regression.utils.paths import EXPORTS_DIR, PAIRED_INDICES_DIR, ensure_dir


def _export_dill_spectra(
    dill_path: Path,
    *,
    dataset_name: str,
    source: str,
    export_config: ExportConfig,
    registry: DatasetRegistry | None,
) -> Path:
    records = dill_spectra_to_records(
        dill_path,
        source=source,
        counts_length=export_config.counts_length,
        peak_top_k=export_config.peak_top_k,
    )
    bundle_dir = ensure_dir(EXPORTS_DIR / dataset_name)
    write_export_bundle(
        bundle_dir,
        records,
        dataset_name=dataset_name,
        manifest_extras={"source": source, "origin": str(dill_path)},
    )
    if registry is not None:
        registry.register(DatasetSpec(name=dataset_name, bundle_dir=bundle_dir, source=source))
    return bundle_dir


def export_real_spectra(
    dill_path: Path,
    *,
    dataset_name: str = "real_main",
    export_config: ExportConfig = ExportConfig(),
    registry: DatasetRegistry | None = None,
) -> Path:
    return _export_dill_spectra(
        dill_path,
        dataset_name=dataset_name,
        source="real",
        export_config=export_config,
        registry=registry,
    )


def export_simulated_spectra(
    dill_path: Path,
    *,
    dataset_name: str = "simulated_main",
    export_config: ExportConfig = ExportConfig(),
    registry: DatasetRegistry | None = None,
) -> Path:
    return _export_dill_spectra(
        dill_path,
        dataset_name=dataset_name,
        source="simulated",
        export_config=export_config,
        registry=registry,
    )


def export_improved_simulated_spectra(
    dill_path: Path,
    *,
    dataset_name: str = "improved_simulated_main",
    export_config: ExportConfig = ExportConfig(),
    registry: DatasetRegistry | None = None,
) -> Path:
    return _export_dill_spectra(
        dill_path,
        dataset_name=dataset_name,
        source="improved_simulated",
        export_config=export_config,
        registry=registry,
    )


def export_synthetic_npz(
    npz_path: Path,
    *,
    dataset_name: str | None = None,
    registry: DatasetRegistry | None = None,
) -> Path:
    resolved_name = dataset_name or npz_path.stem
    records, extras = synthetic_npz_to_records(npz_path)
    bundle_dir = ensure_dir(EXPORTS_DIR / resolved_name)
    write_export_bundle(
        bundle_dir,
        records,
        dataset_name=resolved_name,
        manifest_extras={"source": "synthetic", "origin": str(npz_path), **extras},
    )
    if registry is not None:
        registry.register(
            DatasetSpec(
                name=resolved_name,
                bundle_dir=bundle_dir,
                source="synthetic",
                stage=int(str(extras["stage_id"])[1:]),
            )
        )
    return bundle_dir


def pair_real_and_simulated_exports(
    real_bundle_dir: Path,
    simulated_bundle_dir: Path,
    *,
    pairing_config: PairingConfig = PairingConfig(),
    registry: DatasetRegistry | None = None,
) -> Path:
    ensure_dir(PAIRED_INDICES_DIR)
    manifest_name = f"{real_bundle_dir.name}__{simulated_bundle_dir.name}__pairs.json"
    manifest_path = PAIRED_INDICES_DIR / manifest_name
    pairs = build_pairs_from_bundles(
        real_bundle_dir,
        simulated_bundle_dir,
        manifest_path=manifest_path,
        live_time_tolerance=pairing_config.live_time_tolerance,
        flux_tolerance=pairing_config.flux_tolerance,
        composition_distance_threshold=pairing_config.composition_distance_threshold,
    )
    pair_ids = {
        pair.real_sample_id: pair.pair_id
        for pair in pairs
    }
    pair_ids.update({pair.simulated_sample_id: pair.pair_id for pair in pairs})
    update_pair_ids(real_bundle_dir, pair_ids)
    update_pair_ids(simulated_bundle_dir, pair_ids)
    if registry is not None:
        real_spec = registry.get(real_bundle_dir.name)
        registry.register(DatasetSpec(name=real_spec.name, bundle_dir=real_spec.bundle_dir, source=real_spec.source, stage=real_spec.stage, pair_manifest=manifest_path))
        sim_spec = registry.get(simulated_bundle_dir.name)
        registry.register(DatasetSpec(name=sim_spec.name, bundle_dir=sim_spec.bundle_dir, source=sim_spec.source, stage=sim_spec.stage, pair_manifest=manifest_path))
    return manifest_path
