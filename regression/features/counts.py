from __future__ import annotations

import numpy as np


def ensure_length(values: np.ndarray, length: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.shape[0] >= length:
        return array[:length]
    padded = np.zeros(length, dtype=np.float64)
    padded[: array.shape[0]] = array
    return padded


def counts_to_feature_matrix(counts: np.ndarray, *, use_log1p: bool = True) -> np.ndarray:
    array = np.asarray(counts, dtype=np.float64)
    if use_log1p:
        return np.log1p(np.clip(array, a_min=0.0, a_max=None))
    return array
