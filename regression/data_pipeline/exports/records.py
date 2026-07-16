from __future__ import annotations

from typing import Literal, TypedDict

import numpy as np


SourceName = Literal["real", "simulated", "synthetic", "improved_simulated"]


class CanonicalSampleRecord(TypedDict):
    sample_id: str
    pair_id: str | None
    source: SourceName
    stage: int | None
    counts: np.ndarray
    counts_log1p: np.ndarray
    peak_features: np.ndarray | None
    peak_regions: np.ndarray | None
    composition: np.ndarray
    composition_sigma: np.ndarray | None
    metadata: dict[str, object]


REQUIRED_RECORD_KEYS = {
    "sample_id",
    "pair_id",
    "source",
    "stage",
    "counts",
    "counts_log1p",
    "peak_features",
    "peak_regions",
    "composition",
    "composition_sigma",
    "metadata",
}


def validate_record(record: CanonicalSampleRecord) -> None:
    missing = REQUIRED_RECORD_KEYS.difference(record)
    if missing:
        raise KeyError(f"CanonicalSampleRecord is missing keys: {sorted(missing)}")
