from __future__ import annotations

from functools import lru_cache
import inspect
from pathlib import Path
import sys
import types
from typing import Any

import dill
import numpy as np
import pandas as pd

from regression.utils.io import write_json
from regression.utils.paths import REGION_MASKS_DIR, ensure_dir


DEFAULT_COUNTS_LENGTH = 16384
DEFAULT_REAL_PRIOR_NAME = "real_main"


def _patch_pathlib_local() -> None:
    if "pathlib._local" in sys.modules:
        return

    import pathlib

    shim = types.ModuleType("pathlib._local")
    shim.Path = pathlib.Path
    shim.PurePath = pathlib.PurePath
    shim.PosixPath = pathlib.PosixPath
    shim.PurePosixPath = pathlib.PurePosixPath
    shim.WindowsPath = getattr(pathlib, "WindowsPath", pathlib.PosixPath)
    shim.PureWindowsPath = getattr(pathlib, "PureWindowsPath", pathlib.PurePosixPath)
    sys.modules["pathlib._local"] = shim


def _patch_pandas_string_dtype() -> None:
    signature = inspect.signature(pd.StringDtype)
    if "na_value" in signature.parameters:
        return

    original_init = pd.StringDtype.__init__
    if getattr(original_init, "_codex_compat", False):
        return

    def compat_init(self, storage=None, na_value=None):  # type: ignore[no-untyped-def]
        return original_init(self, storage=storage)

    compat_init._codex_compat = True  # type: ignore[attr-defined]
    pd.StringDtype.__init__ = compat_init  # type: ignore[assignment]


def _patch_pandas_string_array_setstate() -> None:
    try:
        from pandas.core.arrays.string_ import StringArray
    except Exception:
        return

    original_setstate = StringArray.__setstate__
    if getattr(original_setstate, "_codex_compat", False):
        return

    def compat_setstate(self, state):  # type: ignore[no-untyped-def]
        try:
            return original_setstate(self, state)
        except NotImplementedError:
            if (
                isinstance(state, tuple)
                and len(state) == 2
                and isinstance(state[1], np.ndarray)
            ):
                return StringArray.__init__(self, np.asarray(state[1], dtype=object), copy=False)
            raise

    compat_setstate._codex_compat = True  # type: ignore[attr-defined]
    StringArray.__setstate__ = compat_setstate  # type: ignore[assignment]


def load_dill_payload(path: Path) -> Any:
    _patch_pathlib_local()
    _patch_pandas_string_dtype()
    _patch_pandas_string_array_setstate()
    with path.open("rb") as handle:
        return dill.load(handle)


def _energy_axis_from_spectrum(spec: Any, counts_length: int) -> np.ndarray:
    if hasattr(spec, "energy_level") and "Energy" in spec.energy_level.columns:
        return np.asarray(spec.energy_level["Energy"], dtype=np.float64)[:counts_length]
    return np.arange(counts_length, dtype=np.float64)


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.astype(np.float64, copy=True)
    radius = max(1, int(window))
    kernel = np.ones(radius, dtype=np.float64) / float(radius)
    return np.convolve(values, kernel, mode="same")


def _robust_positive_scale(values: np.ndarray, quantile: float = 0.95) -> float:
    positive = np.asarray(values[np.asarray(values) > 0.0], dtype=np.float64)
    if positive.size == 0:
        return 1.0
    scale = float(np.quantile(positive, quantile))
    return scale if scale > 1e-8 else 1.0


def _local_maxima(values: np.ndarray) -> np.ndarray:
    if values.shape[0] < 3:
        return np.zeros(values.shape[0], dtype=bool)
    maxima = np.zeros(values.shape[0], dtype=bool)
    maxima[1:-1] = (values[1:-1] >= values[:-2]) & (values[1:-1] > values[2:])
    return maxima


def _estimate_peak_half_width(residual: np.ndarray, index: int, *, level_fraction: float = 0.35, max_width: int = 64) -> int:
    peak_height = float(residual[index])
    if peak_height <= 0.0:
        return 1
    threshold = peak_height * level_fraction
    left = index
    right = index
    lower = max(0, index - max_width)
    upper = min(residual.shape[0] - 1, index + max_width)
    while left > lower and float(residual[left - 1]) >= threshold:
        left -= 1
    while right < upper and float(residual[right + 1]) >= threshold:
        right += 1
    return max(1, right - left + 1)


def _estimate_peak_area(residual: np.ndarray, index: int, width: int) -> float:
    half_width = max(1, int(width))
    start = max(0, index - half_width)
    end = min(residual.shape[0], index + half_width + 1)
    return float(np.sum(np.clip(residual[start:end], a_min=0.0, a_max=None)))


def _add_gaussian_peak(mask: np.ndarray, center_index: int, amplitude: float, sigma_bins: float) -> None:
    if amplitude <= 0.0 or sigma_bins <= 0.0:
        return
    radius = max(2, int(np.ceil(4.0 * sigma_bins)))
    start = max(0, center_index - radius)
    end = min(mask.shape[0], center_index + radius + 1)
    positions = np.arange(start, end, dtype=np.float64)
    gaussian = amplitude * np.exp(-0.5 * ((positions - float(center_index)) / float(sigma_bins)) ** 2)
    mask[start:end] += gaussian


def _counts_based_peak_mask(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    log_counts = np.log1p(np.clip(counts, a_min=0.0, a_max=None))
    coarse_baseline = _moving_average(log_counts, window=81)
    residual = np.clip(log_counts - coarse_baseline, a_min=0.0, a_max=None)
    residual = np.clip(_moving_average(residual, window=3), a_min=0.0, a_max=None)

    maxima = _local_maxima(residual)
    candidate_indices = np.where(maxima)[0]
    if candidate_indices.size == 0:
        return np.zeros_like(log_counts, dtype=np.float32)

    height_scale = _robust_positive_scale(residual)
    provisional_areas = []
    provisional_widths = []
    for index in candidate_indices.tolist():
        width = _estimate_peak_half_width(residual, index)
        provisional_widths.append(width)
        provisional_areas.append(_estimate_peak_area(residual, index, width))
    area_scale = _robust_positive_scale(np.asarray(provisional_areas, dtype=np.float64))

    mask = np.zeros_like(log_counts, dtype=np.float64)
    for index, width, area in zip(candidate_indices.tolist(), provisional_widths, provisional_areas, strict=False):
        peak_height = float(residual[index])
        height_score = min(1.0, peak_height / height_scale)
        area_score = min(1.0, np.log1p(area) / np.log1p(area_scale))
        amplitude = 0.65 * height_score + 0.35 * area_score
        sigma_bins = max(1.0, width / 2.0)
        _add_gaussian_peak(mask, index, amplitude, sigma_bins)

    return np.clip(1.0 - np.exp(-mask), 0.0, 1.0).astype(np.float32)


def _energy_to_index(energy_axis: np.ndarray, energy: float) -> int:
    index = int(np.searchsorted(energy_axis, energy, side="left"))
    return int(np.clip(index, 0, energy_axis.shape[0] - 1))


def _width_to_sigma_bins(width_value: float, energy_step: float) -> float:
    if not np.isfinite(width_value) or width_value <= 0.0:
        return 2.0
    return max(1.0, float(width_value) / max(energy_step, 1e-6))


def _peaklist_based_mask(peaks: Any, energy_axis: np.ndarray, counts_length: int) -> np.ndarray:
    mask = np.zeros(counts_length, dtype=np.float64)
    if peaks is None or len(peaks) == 0:
        return mask.astype(np.float32)

    working = peaks.copy()
    if "ENERGY" not in working.columns:
        return mask.astype(np.float32)
    if "COUNTS" not in working.columns:
        working["COUNTS"] = 0.0

    energy_step = float(np.median(np.diff(energy_axis))) if energy_axis.shape[0] > 1 else 1.0
    counts_values = working["COUNTS"].to_numpy(dtype=np.float64)
    count_scale = _robust_positive_scale(np.log1p(np.clip(counts_values, a_min=0.0, a_max=None)))

    width_column = None
    for candidate in ("SLIM", "keV"):
        if candidate in working.columns:
            width_column = candidate
            break

    for _, row in working.iterrows():
        energy = float(row["ENERGY"])
        peak_index = _energy_to_index(energy_axis, energy)
        peak_counts = max(0.0, float(row.get("COUNTS", 0.0)))
        size_score = min(1.0, np.log1p(peak_counts) / np.log1p(count_scale))
        sigma_bins = 2.0
        if width_column is not None:
            sigma_bins = _width_to_sigma_bins(float(row.get(width_column, 0.0)), energy_step)
        amplitude = 0.7 + 0.3 * size_score
        _add_gaussian_peak(mask, peak_index, amplitude, sigma_bins)

    return np.clip(1.0 - np.exp(-mask), 0.0, 1.0).astype(np.float32)


def build_peak_probability_mask(
    counts: np.ndarray,
    *,
    energy_axis: np.ndarray | None = None,
    peaks: Any = None,
    peak_prior: np.ndarray | None = None,
) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    counts_length = counts.shape[0]
    resolved_energy_axis = np.asarray(energy_axis, dtype=np.float64).reshape(-1) if energy_axis is not None else np.arange(counts_length, dtype=np.float64)
    if resolved_energy_axis.shape[0] != counts_length:
        resolved_energy_axis = resolved_energy_axis[:counts_length]

    counts_mask = _counts_based_peak_mask(counts)
    peaklist_mask = _peaklist_based_mask(peaks, resolved_energy_axis, counts_length)

    combined = 0.55 * counts_mask + 0.45 * peaklist_mask
    if peak_prior is not None and len(peak_prior):
        aligned_prior = np.asarray(peak_prior, dtype=np.float32).reshape(-1)[:counts_length]
        combined = 0.8 * combined + 0.2 * aligned_prior
    return np.clip(combined, 0.0, 1.0).astype(np.float32)


def build_spectrum_peak_probability_mask(
    spec: Any,
    *,
    counts_length: int = DEFAULT_COUNTS_LENGTH,
    peak_prior: np.ndarray | None = None,
) -> np.ndarray:
    column = "Normalized Counts" if "Normalized Counts" in spec.energy_level.columns else "Counts"
    counts = np.asarray(spec.energy_level[column], dtype=np.float64)[:counts_length]
    energy_axis = _energy_axis_from_spectrum(spec, counts_length)
    return build_peak_probability_mask(
        counts,
        energy_axis=energy_axis,
        peaks=getattr(spec, "peaks", None),
        peak_prior=peak_prior,
    )


def _histogram_peak_positions(spectra: list[Any], energy_axis: np.ndarray) -> np.ndarray:
    histogram = np.zeros_like(energy_axis, dtype=np.float64)
    for spec in spectra:
        peaks = getattr(spec, "peaks", None)
        if peaks is None or "ENERGY" not in peaks.columns:
            continue
        peak_energies = peaks["ENERGY"].to_numpy(dtype=np.float64)
        peak_indices = np.searchsorted(energy_axis, peak_energies, side="left")
        peak_indices = np.clip(peak_indices, 0, len(energy_axis) - 1)
        np.add.at(histogram, peak_indices, 1.0)
    return histogram


def _weighted_peak_probability_prior(spectra: list[Any], energy_axis: np.ndarray) -> np.ndarray:
    prior = np.zeros_like(energy_axis, dtype=np.float64)
    energy_step = float(np.median(np.diff(energy_axis))) if energy_axis.shape[0] > 1 else 1.0
    all_peak_counts: list[float] = []
    for spec in spectra:
        peaks = getattr(spec, "peaks", None)
        if peaks is None or len(peaks) == 0 or "ENERGY" not in peaks.columns:
            continue
        if "COUNTS" in peaks.columns:
            all_peak_counts.extend(np.maximum(peaks["COUNTS"].to_numpy(dtype=np.float64), 0.0).tolist())
    count_scale = _robust_positive_scale(np.log1p(np.asarray(all_peak_counts, dtype=np.float64))) if all_peak_counts else 1.0

    for spec in spectra:
        peaks = getattr(spec, "peaks", None)
        if peaks is None or len(peaks) == 0 or "ENERGY" not in peaks.columns:
            continue
        working = peaks.copy()
        if "COUNTS" not in working.columns:
            working["COUNTS"] = 0.0
        width_column = None
        for candidate in ("SLIM", "keV"):
            if candidate in working.columns:
                width_column = candidate
                break
        for _, row in working.iterrows():
            peak_index = _energy_to_index(energy_axis, float(row["ENERGY"]))
            peak_counts = max(0.0, float(row.get("COUNTS", 0.0)))
            size_score = min(1.0, np.log1p(peak_counts) / np.log1p(count_scale))
            sigma_bins = 2.0
            if width_column is not None:
                sigma_bins = _width_to_sigma_bins(float(row.get(width_column, 0.0)), energy_step)
            _add_gaussian_peak(prior, peak_index, 0.7 + 0.3 * size_score, sigma_bins)
    return np.clip(1.0 - np.exp(-prior), 0.0, 1.0).astype(np.float32)


def _expand_mask(indices: np.ndarray, *, width: int, length: int) -> np.ndarray:
    mask = np.zeros(length, dtype=np.int8)
    for index in indices.tolist():
        start = max(0, index - width)
        end = min(length, index + width + 1)
        mask[start:end] = 1
    return mask


def build_region_masks(
    spectra_dill: Path,
    *,
    counts_length: int = DEFAULT_COUNTS_LENGTH,
    dense_top_k: int = 128,
    element_top_k: int = 96,
    neighborhood: int = 3,
) -> dict[str, np.ndarray]:
    spectra = list(load_dill_payload(spectra_dill))
    if not spectra:
        raise ValueError(f"No spectra available in {spectra_dill}")

    energy_axis = _energy_axis_from_spectrum(spectra[0], counts_length)
    global_hist = _histogram_peak_positions(spectra, energy_axis)
    dense_indices = np.argsort(-global_hist)[:dense_top_k]
    peak_dense_mask = _expand_mask(dense_indices, width=neighborhood, length=counts_length)

    fe_values = np.asarray([float(spec.composition.loc[26, "w%\nel/el"]) for spec in spectra], dtype=np.float64)
    cl_values = np.asarray([float(spec.composition.loc[17, "w%\nel/el"]) for spec in spectra], dtype=np.float64)

    def element_mask(values: np.ndarray) -> np.ndarray:
        high_cut = float(np.quantile(values, 0.75))
        low_cut = float(np.quantile(values, 0.25))
        high_specs = [spec for spec, value in zip(spectra, values, strict=False) if value >= high_cut]
        low_specs = [spec for spec, value in zip(spectra, values, strict=False) if value <= low_cut]
        high_hist = _histogram_peak_positions(high_specs, energy_axis)
        low_hist = _histogram_peak_positions(low_specs, energy_axis)
        score = high_hist - low_hist
        top_indices = np.argsort(-score)[:element_top_k]
        return _expand_mask(top_indices, width=neighborhood, length=counts_length)

    fe_peak_mask = element_mask(fe_values)
    cl_peak_mask = element_mask(cl_values)
    occupied = np.clip(peak_dense_mask + fe_peak_mask + cl_peak_mask, 0, 1)
    background_mask = (1 - occupied).astype(np.int8)
    peak_probability_prior = _weighted_peak_probability_prior(spectra, energy_axis)
    return {
        "peak_dense_mask": peak_dense_mask.astype(np.int8),
        "fe_peak_mask": fe_peak_mask.astype(np.int8),
        "cl_peak_mask": cl_peak_mask.astype(np.int8),
        "background_mask": background_mask,
        "global_peak_histogram": global_hist.astype(np.float64),
        "peak_probability_prior": peak_probability_prior.astype(np.float32),
        "energy_axis": energy_axis.astype(np.float64),
    }


@lru_cache(maxsize=8)
def load_peak_probability_prior(prior_name: str = DEFAULT_REAL_PRIOR_NAME) -> np.ndarray | None:
    path = REGION_MASKS_DIR / f"{prior_name}_region_masks.npz"
    if not path.exists():
        return None
    payload = np.load(path, allow_pickle=False)
    if "peak_probability_prior" not in payload.files:
        return None
    return np.asarray(payload["peak_probability_prior"], dtype=np.float32)


def save_region_masks(
    spectra_dill: Path,
    *,
    output_name: str = DEFAULT_REAL_PRIOR_NAME,
    counts_length: int = DEFAULT_COUNTS_LENGTH,
    dense_top_k: int = 128,
    element_top_k: int = 96,
    neighborhood: int = 3,
) -> Path:
    ensure_dir(REGION_MASKS_DIR)
    masks = build_region_masks(
        spectra_dill,
        counts_length=counts_length,
        dense_top_k=dense_top_k,
        element_top_k=element_top_k,
        neighborhood=neighborhood,
    )
    npz_path = REGION_MASKS_DIR / f"{output_name}_region_masks.npz"
    np.savez_compressed(npz_path, **masks)
    write_json(
        REGION_MASKS_DIR / f"{output_name}_region_masks.json",
        {
            "source_dill": str(spectra_dill),
            "counts_length": counts_length,
            "dense_top_k": dense_top_k,
            "element_top_k": element_top_k,
            "neighborhood": neighborhood,
            "mask_shapes": {key: list(value.shape) for key, value in masks.items()},
            "contains_peak_probability_prior": True,
        },
    )
    load_peak_probability_prior.cache_clear()
    return npz_path
