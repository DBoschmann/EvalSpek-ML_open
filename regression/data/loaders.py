from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from regression.data_pipeline.exports.writer import ExportBundle, load_export_bundle
from regression.features.fusion import fuse_feature_blocks


FEATURE_MODES = {"counts_only", "peak_only", "counts_peak_fused"}


@dataclass
class LoadedDataset:
    bundle: ExportBundle
    indices: np.ndarray
    feature_mode: str
    inputs: np.ndarray
    targets: np.ndarray

    @property
    def metadata_rows(self) -> list[dict[str, object]]:
        return [self.bundle.metadata_rows[index] for index in self.indices.tolist()]


class ArrayBackedDataset(Dataset):
    def __init__(self, inputs: np.ndarray, targets: np.ndarray):
        self.inputs = torch.as_tensor(inputs, dtype=torch.float32)
        self.targets = torch.as_tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, index: int):
        return self.inputs[index], self.targets[index]


def _resolve_indices(bundle: ExportBundle, *, sources: Sequence[str] | None, stages: Sequence[int] | None, paired_only: bool) -> np.ndarray:
    selected: list[int] = []
    source_set = set(sources) if sources is not None else None
    stage_set = set(stages) if stages is not None else None
    for index, row in enumerate(bundle.metadata_rows):
        if source_set is not None and row["source"] not in source_set:
            continue
        if stage_set is not None and row.get("stage") not in stage_set:
            continue
        if paired_only and not row.get("pair_id"):
            continue
        selected.append(index)
    return np.asarray(selected, dtype=np.int64)


def build_feature_matrix(bundle: ExportBundle, indices: np.ndarray, *, feature_mode: str) -> np.ndarray:
    if feature_mode not in FEATURE_MODES:
        raise ValueError(f"Unsupported feature mode '{feature_mode}'. Expected one of {sorted(FEATURE_MODES)}.")
    counts = bundle.arrays["counts_log1p"][indices]
    peaks = bundle.arrays["peak_features"][indices]
    if feature_mode == "counts_only":
        return counts
    if feature_mode == "peak_only":
        return peaks
    return fuse_feature_blocks(counts, peaks)


def load_exported_dataset(
    bundle_dir: Path,
    *,
    feature_mode: str = "counts_only",
    sources: Sequence[str] | None = None,
    stages: Sequence[int] | None = None,
    paired_only: bool = False,
) -> LoadedDataset:
    bundle = load_export_bundle(bundle_dir)
    indices = _resolve_indices(bundle, sources=sources, stages=stages, paired_only=paired_only)
    inputs = build_feature_matrix(bundle, indices, feature_mode=feature_mode)
    targets = bundle.arrays["composition"][indices]
    return LoadedDataset(bundle=bundle, indices=indices, feature_mode=feature_mode, inputs=inputs, targets=targets)
