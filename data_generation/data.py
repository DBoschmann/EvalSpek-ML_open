from __future__ import annotations

import sys
import types
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dill
import numpy as np
import pandas as pd


INPUT_SCALING_MODES: tuple[str, ...] = (
    "log1p",
    "log1p_global_robust",
)
DEFAULT_CHANNEL_START = 100
DEFAULT_CHANNEL_STOP = 12800


def available_input_scaling_modes() -> tuple[str, ...]:
    return INPUT_SCALING_MODES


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


def save_dill_payload(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        dill.dump(payload, handle)
    return path


def load_spectrum_collection(path: Path) -> list[Any]:
    payload = load_dill_payload(path)
    if isinstance(payload, list):
        return payload
    if hasattr(payload, "original_spectra_list"):
        return list(payload.original_spectra_list)
    raise TypeError(f"Unsupported dill payload type: {type(payload)!r}")


def extract_normalized_counts(
    spec: Any,
    *,
    counts_length: int,
    channel_start: int = 0,
    channel_stop: int | None = None,
) -> np.ndarray:
    if getattr(spec, "energy_level", None) is None:
        raise ValueError(f"Spectrum {getattr(spec, 'name', '<unknown>')} has no energy_level.")
    if "Normalized Counts" not in spec.energy_level.columns:
        spec.normalize_counts()
    values = spec.energy_level["Normalized Counts"].to_numpy(dtype=np.float32)
    clipped = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    clipped = np.clip(clipped, 0.0, 1.0e10)
    if channel_start < 0:
        raise ValueError(f"channel_start must be non-negative, got {channel_start}.")
    resolved_channel_stop = channel_start + counts_length - 1 if channel_stop is None else int(channel_stop)
    if resolved_channel_stop < channel_start:
        raise ValueError(
            f"channel_stop must be greater than or equal to channel_start, got {resolved_channel_stop} < {channel_start}."
        )
    target_length = resolved_channel_stop - channel_start + 1
    if counts_length != target_length:
        raise ValueError(
            f"counts_length ({counts_length}) must match the channel window length ({target_length})."
        )
    start = min(int(channel_start), clipped.shape[0])
    stop = min(int(resolved_channel_stop) + 1, clipped.shape[0])
    window = clipped[start:stop]
    if window.shape[0] >= counts_length:
        return window[:counts_length].copy()
    padded = np.zeros(counts_length, dtype=np.float32)
    padded[: window.shape[0]] = window
    return padded


def extract_composition(spec: Any) -> np.ndarray:
    return np.asarray(
        [
            float(spec.composition.loc[17, "w%\nel/el"]),
            float(spec.composition.loc[26, "w%\nel/el"]),
        ],
        dtype=np.float32,
    )


def extract_composition_sigma(spec: Any) -> np.ndarray | None:
    if not hasattr(spec, "composition") or "sigma" not in spec.composition.columns:
        return None
    return np.asarray(
        [
            float(spec.composition.loc[17, "sigma"]),
            float(spec.composition.loc[26, "sigma"]),
        ],
        dtype=np.float32,
    )


def metadata_feature_vector(spec: Any) -> np.ndarray:
    live_time = float(getattr(spec, "live_time", 0.0))
    flux = float(getattr(spec, "flux", 0.0))
    weight = float(getattr(spec, "weight", 0.0))
    return np.asarray(
        [
            np.log1p(max(live_time, 0.0)),
            np.log1p(max(flux, 0.0)),
            np.log1p(max(weight, 0.0)),
        ],
        dtype=np.float32,
    )


def spectrum_conditioning_vector(spec: Any, mode: str) -> np.ndarray:
    if mode == "none":
        return np.zeros(0, dtype=np.float32)
    if mode == "metadata":
        return metadata_feature_vector(spec)
    if mode == "composition":
        return extract_composition(spec)
    if mode == "metadata_composition":
        return np.concatenate([metadata_feature_vector(spec), extract_composition(spec)], axis=0).astype(np.float32)
    raise ValueError(
        f"Unsupported conditioning mode '{mode}'. "
        "Expected one of ['none', 'metadata', 'composition', 'metadata_composition']."
    )


def fit_input_scaling_stats(log_inputs: np.ndarray, mode: str) -> dict[str, float | str]:
    if mode == "log1p":
        return {
            "mode": mode,
            "offset": 0.0,
            "scale": 1.0,
        }
    if mode == "log1p_global_robust":
        offset = float(np.quantile(log_inputs, 0.01))
        upper = float(np.quantile(log_inputs, 0.995))
        scale = max(upper - offset, 1e-6)
        return {
            "mode": mode,
            "offset": offset,
            "scale": scale,
            "robust_low_quantile": 0.01,
            "robust_high_quantile": 0.995,
        }
    raise ValueError(
        f"Unsupported input scaling mode '{mode}'. "
        f"Expected one of {list(INPUT_SCALING_MODES)}."
    )


def transform_log1p_inputs(log_inputs: np.ndarray, scaling_stats: dict[str, float | str] | None) -> np.ndarray:
    if scaling_stats is None:
        return log_inputs.astype(np.float32, copy=False)
    mode = str(scaling_stats.get("mode", "log1p"))
    if mode == "log1p":
        return log_inputs.astype(np.float32, copy=False)
    if mode == "log1p_global_robust":
        offset = float(scaling_stats.get("offset", 0.0))
        scale = max(float(scaling_stats.get("scale", 1.0)), 1e-6)
        return ((log_inputs.astype(np.float32, copy=False) - offset) / scale).astype(np.float32, copy=False)
    raise ValueError(
        f"Unsupported input scaling mode '{mode}'. "
        f"Expected one of {list(INPUT_SCALING_MODES)}."
    )


@dataclass
class PairBundle:
    pair_ids: list[str]
    real_names: list[str]
    simulated_names: list[str]
    channel_start: int
    channel_stop: int
    simulated_counts_log1p: np.ndarray
    real_counts_log1p: np.ndarray
    delta: np.ndarray
    composition: np.ndarray
    composition_sigma: np.ndarray | None
    metadata_features: np.ndarray
    peak_regions: np.ndarray | None
    metadata_rows: list[dict[str, object]]

    def __len__(self) -> int:
        return len(self.pair_ids)

    def conditioning(self, mode: str = "none") -> np.ndarray:
        if mode == "none":
            return np.zeros((len(self), 0), dtype=np.float32)
        if mode == "metadata":
            return self.metadata_features.astype(np.float32, copy=False)
        if mode == "composition":
            return self.composition.astype(np.float32, copy=False)
        if mode == "metadata_composition":
            return np.concatenate([self.metadata_features, self.composition], axis=1).astype(np.float32, copy=False)
        raise ValueError(
            f"Unsupported conditioning mode '{mode}'. "
            "Expected one of ['none', 'metadata', 'composition', 'metadata_composition']."
        )


def load_pair_bundle(
    pair_dill: Path,
    *,
    counts_length: int = 2**14,
    channel_start: int = 0,
    channel_stop: int | None = None,
    max_pairs: int | None = None,
    seed: int = 42,
    excluded_pair_ids: set[str] | None = None,
) -> PairBundle:
    payload = load_dill_payload(pair_dill)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict payload in {pair_dill}, got {type(payload)!r}")

    items = sorted(payload.items(), key=lambda item: item[0])
    if excluded_pair_ids:
        items = [item for item in items if str(item[0]) not in excluded_pair_ids]
    if max_pairs is not None and max_pairs < len(items):
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(len(items), size=max_pairs, replace=False))
        items = [items[index] for index in chosen.tolist()]

    pair_ids: list[str] = []
    real_names: list[str] = []
    simulated_names: list[str] = []
    sim_log_rows: list[np.ndarray] = []
    real_log_rows: list[np.ndarray] = []
    composition_rows: list[np.ndarray] = []
    sigma_rows: list[np.ndarray] = []
    metadata_feature_rows: list[np.ndarray] = []
    peak_region_rows: list[np.ndarray] = []
    metadata_rows: list[dict[str, object]] = []

    resolved_channel_stop = channel_start + counts_length - 1 if channel_stop is None else int(channel_stop)
    from regression.features.regions import build_spectrum_peak_probability_mask, load_peak_probability_prior

    peak_prior = load_peak_probability_prior()

    for pair_key, (real_spec, sim_spec) in items:
        sim_counts = extract_normalized_counts(
            sim_spec,
            counts_length=counts_length,
            channel_start=channel_start,
            channel_stop=resolved_channel_stop,
        )
        real_counts = extract_normalized_counts(
            real_spec,
            counts_length=counts_length,
            channel_start=channel_start,
            channel_stop=resolved_channel_stop,
        )
        sim_log = np.log1p(sim_counts)
        real_log = np.log1p(real_counts)
        composition = extract_composition(real_spec)
        composition_sigma = extract_composition_sigma(real_spec)
        metadata_features = metadata_feature_vector(real_spec)
        full_mask = build_spectrum_peak_probability_mask(
            real_spec,
            counts_length=resolved_channel_stop + 1,
            peak_prior=peak_prior,
        )
        window_mask = np.asarray(
            full_mask[channel_start : resolved_channel_stop + 1],
            dtype=np.float32,
        )
        if window_mask.shape[0] < counts_length:
            padded_mask = np.zeros(counts_length, dtype=np.float32)
            padded_mask[: window_mask.shape[0]] = window_mask
            window_mask = padded_mask
        else:
            window_mask = window_mask[:counts_length]
        peak_region_rows.append(window_mask)

        pair_ids.append(str(pair_key))
        real_names.append(str(getattr(real_spec, "name", pair_key)))
        simulated_names.append(str(getattr(sim_spec, "name", f"{pair_key}sim")))
        sim_log_rows.append(sim_log)
        real_log_rows.append(real_log)
        composition_rows.append(composition)
        if composition_sigma is not None:
            sigma_rows.append(composition_sigma)
        metadata_feature_rows.append(metadata_features)
        metadata_rows.append(
            {
                "pair_id": str(pair_key),
                "real_name": str(getattr(real_spec, "name", pair_key)),
                "simulated_name": str(getattr(sim_spec, "name", f"{pair_key}sim")),
                "live_time": float(getattr(real_spec, "live_time", 0.0)),
                "flux": float(getattr(real_spec, "flux", 0.0)),
                "weight": float(getattr(real_spec, "weight", 0.0)),
                "composition": composition.tolist(),
                "composition_sigma": composition_sigma.tolist() if composition_sigma is not None else None,
            }
        )

    sim_log_array = np.stack(sim_log_rows, axis=0).astype(np.float32)
    real_log_array = np.stack(real_log_rows, axis=0).astype(np.float32)
    composition_array = np.stack(composition_rows, axis=0).astype(np.float32)
    sigma_array = np.stack(sigma_rows, axis=0).astype(np.float32) if sigma_rows and len(sigma_rows) == len(composition_rows) else None
    metadata_feature_array = np.stack(metadata_feature_rows, axis=0).astype(np.float32)
    return PairBundle(
        pair_ids=pair_ids,
        real_names=real_names,
        simulated_names=simulated_names,
        channel_start=int(channel_start),
        channel_stop=int(resolved_channel_stop),
        simulated_counts_log1p=sim_log_array,
        real_counts_log1p=real_log_array,
        delta=(real_log_array - sim_log_array).astype(np.float32),
        composition=composition_array,
        composition_sigma=sigma_array,
        metadata_features=metadata_feature_array,
        peak_regions=np.stack(peak_region_rows, axis=0).astype(np.float32) if peak_region_rows else None,
        metadata_rows=metadata_rows,
    )


def split_pair_indices(
    n_pairs: int,
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n_pairs < 3:
        raise ValueError("At least three paired samples are required.")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(np.arange(n_pairs, dtype=np.int64))

    test_count = min(max(int(round(n_pairs * test_fraction)), 1), n_pairs - 2)
    remaining = n_pairs - test_count
    val_count = min(max(int(round(remaining * val_fraction)), 1), remaining - 1)
    train_count = n_pairs - test_count - val_count

    train_indices = np.sort(shuffled[:train_count])
    val_indices = np.sort(shuffled[train_count:train_count + val_count])
    test_indices = np.sort(shuffled[train_count + val_count:])
    return train_indices, val_indices, test_indices
