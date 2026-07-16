from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from regression.data_pipeline.exports.writer import ExportBundle, load_export_bundle
from regression.utils.io import write_json


@dataclass(frozen=True)
class PairMatch:
    pair_id: str
    real_sample_id: str
    simulated_sample_id: str
    composition_distance: float
    live_time_delta: float
    flux_delta: float


def _group_key(metadata: dict[str, object], *, live_time_tolerance: float, flux_tolerance: float) -> tuple[int, int]:
    live_time = float(metadata.get("live_time", 0.0))
    flux = float(metadata.get("flux", 0.0))
    lt_divisor = live_time_tolerance if live_time_tolerance > 0 else 1.0
    flux_divisor = flux_tolerance if flux_tolerance > 0 else 1.0
    return (round(live_time / lt_divisor), round(flux / flux_divisor))


def build_real_simulated_pairs(
    real_bundle: ExportBundle,
    simulated_bundle: ExportBundle,
    *,
    live_time_tolerance: float = 1e-6,
    flux_tolerance: float = 1e-3,
    composition_distance_threshold: float = 0.1,
) -> list[PairMatch]:
    sim_groups: dict[tuple[int, int], list[int]] = {}
    for index, row in enumerate(simulated_bundle.metadata_rows):
        sim_groups.setdefault(
            _group_key(row["metadata"], live_time_tolerance=live_time_tolerance, flux_tolerance=flux_tolerance),
            [],
        ).append(index)

    candidate_edges: list[tuple[float, int, int, float, float]] = []
    for real_index, real_row in enumerate(real_bundle.metadata_rows):
        group = _group_key(real_row["metadata"], live_time_tolerance=live_time_tolerance, flux_tolerance=flux_tolerance)
        for sim_index in sim_groups.get(group, []):
            composition_distance = float(
                np.linalg.norm(real_bundle.arrays["composition"][real_index] - simulated_bundle.arrays["composition"][sim_index])
            )
            if composition_distance > composition_distance_threshold:
                continue
            real_meta = real_row["metadata"]
            sim_meta = simulated_bundle.metadata_rows[sim_index]["metadata"]
            candidate_edges.append(
                (
                    composition_distance,
                    real_index,
                    sim_index,
                    abs(float(real_meta.get("live_time", 0.0)) - float(sim_meta.get("live_time", 0.0))),
                    abs(float(real_meta.get("flux", 0.0)) - float(sim_meta.get("flux", 0.0))),
                )
            )

    candidate_edges.sort(key=lambda item: (item[0], item[3], item[4], item[1], item[2]))

    matched_real: set[int] = set()
    matched_sim: set[int] = set()
    matches: list[PairMatch] = []
    for composition_distance, real_index, sim_index, live_time_delta, flux_delta in candidate_edges:
        if real_index in matched_real or sim_index in matched_sim:
            continue
        real_sample_id = real_bundle.metadata_rows[real_index]["sample_id"]
        sim_sample_id = simulated_bundle.metadata_rows[sim_index]["sample_id"]
        pair_id = f"pair::{real_sample_id.split('::', 1)[1]}::{sim_sample_id.split('::', 1)[1]}"
        matches.append(
            PairMatch(
                pair_id=pair_id,
                real_sample_id=real_sample_id,
                simulated_sample_id=sim_sample_id,
                composition_distance=composition_distance,
                live_time_delta=live_time_delta,
                flux_delta=flux_delta,
            )
        )
        matched_real.add(real_index)
        matched_sim.add(sim_index)
    return matches


def write_pair_manifest(path: Path, pairs: list[PairMatch], *, config: dict[str, float]) -> None:
    payload = {
        "num_pairs": len(pairs),
        "config": config,
        "pairs": [asdict(pair) for pair in pairs],
    }
    write_json(path, payload)


def load_pair_manifest(path: Path) -> dict[str, object]:
    import json

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_pairs_from_bundles(
    real_bundle_dir: Path,
    simulated_bundle_dir: Path,
    *,
    manifest_path: Path,
    live_time_tolerance: float = 1e-6,
    flux_tolerance: float = 1e-3,
    composition_distance_threshold: float = 0.1,
) -> list[PairMatch]:
    real_bundle = load_export_bundle(real_bundle_dir)
    simulated_bundle = load_export_bundle(simulated_bundle_dir)
    pairs = build_real_simulated_pairs(
        real_bundle,
        simulated_bundle,
        live_time_tolerance=live_time_tolerance,
        flux_tolerance=flux_tolerance,
        composition_distance_threshold=composition_distance_threshold,
    )
    write_pair_manifest(
        manifest_path,
        pairs,
        config={
            "live_time_tolerance": live_time_tolerance,
            "flux_tolerance": flux_tolerance,
            "composition_distance_threshold": composition_distance_threshold,
        },
    )
    return pairs
