from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StandardizationStats:
    mean: np.ndarray
    std: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"mean": self.mean, "std": self.std}


def fit_standardization(values: np.ndarray, *, epsilon: float = 1e-6) -> StandardizationStats:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError("values must be a non-empty two-dimensional array.")
    mean = array.mean(axis=0, keepdims=True)
    std = array.std(axis=0, keepdims=True)
    std = np.where(std > epsilon, std, 1.0)
    return StandardizationStats(mean=mean.astype(np.float32), std=std.astype(np.float32))


def apply_standardization(values: np.ndarray, stats: StandardizationStats | dict[str, np.ndarray]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    mean = np.asarray(stats.mean if isinstance(stats, StandardizationStats) else stats["mean"], dtype=np.float32)
    std = np.asarray(stats.std if isinstance(stats, StandardizationStats) else stats["std"], dtype=np.float32)
    if array.ndim != 2 or mean.ndim != 2 or std.ndim != 2:
        raise ValueError("values, mean, and std must be two-dimensional arrays.")
    if array.shape[1] != mean.shape[1] or mean.shape != std.shape:
        raise ValueError("Feature dimensions in values and standardization statistics do not match.")
    if np.any(std <= 0):
        raise ValueError("Standard deviations must be positive.")
    return np.asarray((array - mean) / std, dtype=np.float32)
