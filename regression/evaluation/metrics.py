from __future__ import annotations

import numpy as np


def composition_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean((pred - true) ** 2))


def composition_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(pred - true)))


def _per_element_mse(y_true: np.ndarray, y_pred: np.ndarray) -> list[float]:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    return np.mean((pred - true) ** 2, axis=0).astype(np.float64).tolist()


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    array = np.asarray(weights, dtype=np.float64)
    denom = np.sum(array, axis=1, keepdims=True)
    denom = np.where(denom > 1e-8, denom, 1.0)
    return array / denom


def reconstruction_global_mse(x_true: np.ndarray, x_pred: np.ndarray) -> float:
    true = np.asarray(x_true, dtype=np.float64)
    pred = np.asarray(x_pred, dtype=np.float64)
    return float(np.mean((pred - true) ** 2))


def reconstruction_peak_weighted_mse(
    x_true: np.ndarray,
    x_pred: np.ndarray,
    peak_regions: np.ndarray,
    *,
    peak_weight: float = 2.0,
) -> float:
    true = np.asarray(x_true, dtype=np.float64)
    pred = np.asarray(x_pred, dtype=np.float64)
    peak = np.asarray(peak_regions, dtype=np.float64)
    weights = _normalize_weights(1.0 + peak_weight * peak)
    error = (pred - true) ** 2
    return float(np.mean(np.sum(weights * error, axis=1)))


def reconstruction_background_mse(
    x_true: np.ndarray,
    x_pred: np.ndarray,
    peak_regions: np.ndarray,
    *,
    background_weight: float = 2.0,
) -> float:
    true = np.asarray(x_true, dtype=np.float64)
    pred = np.asarray(x_pred, dtype=np.float64)
    background = 1.0 - np.asarray(peak_regions, dtype=np.float64)
    weights = _normalize_weights(1.0 + background_weight * background)
    error = (pred - true) ** 2
    return float(np.mean(np.sum(weights * error, axis=1)))


def reconstruction_huber(x_true: np.ndarray, x_pred: np.ndarray, *, delta: float = 1.0) -> float:
    true = np.asarray(x_true, dtype=np.float64)
    pred = np.asarray(x_pred, dtype=np.float64)
    residual = np.abs(pred - true)
    quadratic = np.minimum(residual, delta)
    linear = residual - quadratic
    return float(np.mean(0.5 * quadratic ** 2 + delta * linear))


def summarize_composition_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    return {
        "composition_mse": composition_mse(y_true, y_pred),
        "composition_mae": composition_mae(y_true, y_pred),
        "per_element_mse": _per_element_mse(y_true, y_pred),
    }


def summarize_reconstruction_metrics(
    x_true: np.ndarray,
    x_pred: np.ndarray,
    peak_regions: np.ndarray,
) -> dict[str, float]:
    return {
        "recon_global_mse": reconstruction_global_mse(x_true, x_pred),
        "recon_peak_weighted_mse": reconstruction_peak_weighted_mse(x_true, x_pred, peak_regions),
        "recon_background_mse": reconstruction_background_mse(x_true, x_pred, peak_regions),
        "recon_huber": reconstruction_huber(x_true, x_pred),
    }
