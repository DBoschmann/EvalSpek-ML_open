from __future__ import annotations

import numpy as np


def resample_signal(signal: np.ndarray, output_length: int) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if output_length <= 1:
        raise ValueError("output_length must be greater than 1.")
    if signal.size == 0:
        raise ValueError("signal must contain at least one value.")
    if signal.size == output_length:
        return signal.copy()

    x_old = np.linspace(0.0, 1.0, signal.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, output_length, dtype=np.float32)
    return np.interp(x_new, x_old, signal).astype(np.float32)


def compute_gadf(signal: np.ndarray, image_size: int) -> np.ndarray:
    series, scaled, phi = _polar_projection(signal, image_size)
    gadf = np.sin(phi[:, None] - phi[None, :])
    return ((gadf + 1.0) / 2.0).astype(np.float32)


def _polar_projection(signal: np.ndarray, image_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    series = resample_signal(signal, image_size)
    ts_min = float(series.min())
    ts_max = float(series.max())

    if ts_max - ts_min > 1e-8:
        scaled = (series - ts_min) / (ts_max - ts_min)
        scaled = scaled * 2.0 - 1.0
    else:
        scaled = np.zeros_like(series, dtype=np.float32)

    scaled = np.clip(scaled, -1.0, 1.0)
    phi = np.arccos(scaled)
    return series, scaled.astype(np.float32), phi.astype(np.float32)


def compute_gasf(signal: np.ndarray, image_size: int) -> np.ndarray:
    _, scaled, phi = _polar_projection(signal, image_size)
    gasf = np.cos(phi[:, None] + phi[None, :])
    return ((gasf + 1.0) / 2.0).astype(np.float32)


def _quantize_series(series: np.ndarray, n_bins: int) -> np.ndarray:
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    if float(series.max()) - float(series.min()) <= 1e-8:
        return np.zeros(series.shape[0], dtype=np.int64)

    quantiles = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)
    edges = np.quantile(series, quantiles).astype(np.float32)
    edges = np.maximum.accumulate(edges)
    interior = edges[1:-1]
    if interior.size == 0:
        return np.zeros(series.shape[0], dtype=np.int64)
    return np.digitize(series, interior, right=False).astype(np.int64)


def compute_mtf(signal: np.ndarray, image_size: int, n_bins: int = 8) -> np.ndarray:
    series = resample_signal(signal, image_size)
    states = _quantize_series(series, n_bins)

    transition = np.zeros((n_bins, n_bins), dtype=np.float32)
    for index in range(states.shape[0] - 1):
        transition[states[index], states[index + 1]] += 1.0

    row_sums = transition.sum(axis=1, keepdims=True)
    transition = np.divide(transition, row_sums, out=np.zeros_like(transition), where=row_sums > 0)
    mtf = transition[states[:, None], states[None, :]]
    return mtf.astype(np.float32)


def compute_time_series_image_stack(signal: np.ndarray, image_size: int, mtf_bins: int = 8) -> np.ndarray:
    gadf = compute_gadf(signal, image_size=image_size)
    gasf = compute_gasf(signal, image_size=image_size)
    mtf = compute_mtf(signal, image_size=image_size, n_bins=mtf_bins)
    return np.stack([gadf, gasf, mtf], axis=0).astype(np.float32)
