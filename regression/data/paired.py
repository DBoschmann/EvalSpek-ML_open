from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from regression.data_pipeline.exports.writer import load_export_bundle
from regression.utils.io import read_json


@dataclass(frozen=True)
class PairedArrays:
    pair_ids: list[str]
    real_counts_log1p: np.ndarray
    simulated_counts_log1p: np.ndarray
    real_composition: np.ndarray
    simulated_composition: np.ndarray


def load_pair_manifest(path: Path) -> dict[str, object]:
    return read_json(path)


def load_paired_arrays(real_bundle_dir: Path, simulated_bundle_dir: Path, pair_manifest_path: Path) -> PairedArrays:
    real_bundle = load_export_bundle(real_bundle_dir)
    simulated_bundle = load_export_bundle(simulated_bundle_dir)
    manifest = load_pair_manifest(pair_manifest_path)

    real_lookup = {row["sample_id"]: index for index, row in enumerate(real_bundle.metadata_rows)}
    sim_lookup = {row["sample_id"]: index for index, row in enumerate(simulated_bundle.metadata_rows)}

    pair_ids: list[str] = []
    real_indices: list[int] = []
    sim_indices: list[int] = []
    for pair in manifest["pairs"]:
        pair_ids.append(pair["pair_id"])
        real_indices.append(real_lookup[pair["real_sample_id"]])
        sim_indices.append(sim_lookup[pair["simulated_sample_id"]])

    real_index_array = np.asarray(real_indices, dtype=np.int64)
    sim_index_array = np.asarray(sim_indices, dtype=np.int64)
    return PairedArrays(
        pair_ids=pair_ids,
        real_counts_log1p=real_bundle.arrays["counts_log1p"][real_index_array],
        simulated_counts_log1p=simulated_bundle.arrays["counts_log1p"][sim_index_array],
        real_composition=real_bundle.arrays["composition"][real_index_array],
        simulated_composition=simulated_bundle.arrays["composition"][sim_index_array],
    )
