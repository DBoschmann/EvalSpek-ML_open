from __future__ import annotations

import numpy as np
import pandas as pd


PEAK_FEATURE_COLUMNS: tuple[str, ...] = ("ENERGY", "COUNTS", "keV", "SLIM")
PEAK_SUMMARY_DIM = 6


def peak_feature_dim(top_k: int) -> int:
    return top_k * len(PEAK_FEATURE_COLUMNS) + PEAK_SUMMARY_DIM


def extract_peak_feature_vector(peaks: pd.DataFrame | None, *, top_k: int = 32) -> np.ndarray:
    feature_dim = peak_feature_dim(top_k)
    vector = np.zeros(feature_dim, dtype=np.float64)
    if peaks is None or len(peaks) == 0:
        return vector

    working = peaks.copy()
    for column in PEAK_FEATURE_COLUMNS:
        if column not in working.columns:
            working[column] = 0.0

    counts = working["COUNTS"].to_numpy(dtype=np.float64)
    order = np.argsort(-counts)
    selected = working.iloc[order[:top_k]]
    flattened = selected.loc[:, list(PEAK_FEATURE_COLUMNS)].to_numpy(dtype=np.float64).reshape(-1)
    vector[: flattened.shape[0]] = flattened

    energies = working["ENERGY"].to_numpy(dtype=np.float64)
    vector[-PEAK_SUMMARY_DIM:] = np.array(
        [
            float(len(working)),
            float(np.sum(counts)),
            float(np.max(counts)),
            float(np.mean(counts)),
            float(np.mean(energies)),
            float(np.std(energies)),
        ],
        dtype=np.float64,
    )
    return vector
