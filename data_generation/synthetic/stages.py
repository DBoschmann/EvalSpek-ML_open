from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from data_generation.data import extract_normalized_counts, load_spectrum_collection, save_dill_payload


def _stage_transform(counts: np.ndarray, *, stage_id: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + int(stage_id))
    stage_strength = max(1, int(stage_id))
    signal = counts.astype(np.float32, copy=True)
    noise_scale = 0.005 * stage_strength
    tilt_scale = 0.01 * stage_strength
    smooth_window = min(257, 17 + 8 * stage_strength)

    noise = rng.normal(0.0, noise_scale, size=signal.shape).astype(np.float32)
    trend = np.linspace(-tilt_scale, tilt_scale, signal.shape[0], dtype=np.float32)
    padded = np.pad(signal, (smooth_window // 2, smooth_window // 2), mode="edge")
    kernel = np.ones(smooth_window, dtype=np.float32) / float(smooth_window)
    smooth = np.convolve(padded, kernel, mode="valid").astype(np.float32)
    blended = 0.65 * signal + 0.35 * smooth + noise + trend
    return np.clip(blended, 0.0, 1.0e10)


def generate_stage_synthetic_dill(
    simulated_dill: Path,
    *,
    stage_id: int,
    output_dill: Path,
    counts_length: int = 16384,
    seed: int = 42,
) -> Path:
    spectra = load_spectrum_collection(simulated_dill)
    synthetic_spectra: list[object] = []
    for index, spec in enumerate(spectra):
        synthetic = copy.deepcopy(spec)
        counts = extract_normalized_counts(synthetic, counts_length=counts_length)
        transformed = _stage_transform(counts, stage_id=stage_id, seed=seed + index)
        synthetic.energy_level.loc[synthetic.energy_level.index[:counts_length], "Normalized Counts"] = transformed[:counts_length]
        if "Counts" in synthetic.energy_level.columns:
            synthetic.energy_level.loc[synthetic.energy_level.index[:counts_length], "Counts"] = transformed[:counts_length]
        synthetic.energy_level["Normalized Relative Counts"] = (
            synthetic.energy_level["Normalized Counts"]
            / max(float(np.sum(synthetic.energy_level["Normalized Counts"])), 1e-8)
        )
        synthetic.total_normalized_counts = float(np.sum(synthetic.energy_level["Normalized Counts"]))
        synthetic.spectrum_type = "generated"
        synthetic.synthetic_stage = int(stage_id)
        synthetic.generation_kind = "data_generation_stage_perturbation"
        synthetic_spectra.append(synthetic)
    return save_dill_payload(output_dill, synthetic_spectra)
