from __future__ import annotations

import sys
import types
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import dill
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from classification.gadf import compute_gadf, compute_gasf, compute_mtf, compute_time_series_image_stack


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


def load_spectrum_collection(path: Path) -> list[Any]:
    payload = load_dill_payload(path)
    if isinstance(payload, list):
        return payload
    if hasattr(payload, "original_spectra_list"):
        return list(payload.original_spectra_list)
    raise TypeError(f"Unsupported dill payload type: {type(payload)!r}")


def save_classification_data_dill(
    path: Path,
    *,
    real_spectra: Iterable[Any],
    simulated_spectra: Iterable[Any],
    metadata: dict[str, object] | None = None,
) -> Path:
    payload = {
        "format": "classification_data_v1",
        "classes": {
            "real": {
                "label": 0,
                "source": "real",
                "spectra": list(real_spectra),
            },
            "improved_simulated": {
                "label": 1,
                "source": "improved_simulated",
                "spectra": list(simulated_spectra),
            },
        },
        "metadata": metadata or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        dill.dump(payload, handle)
    return path


def load_classification_data_payload(path: Path) -> tuple[list[Any], list[Any], dict[str, object]]:
    payload = load_dill_payload(path)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict payload in {path}, got {type(payload)!r}")

    if "classes" in payload:
        classes = payload["classes"]
        if not isinstance(classes, dict):
            raise TypeError(f"Expected 'classes' mapping in {path}, got {type(classes)!r}")
        real_block = classes.get("real")
        simulated_block = classes.get("improved_simulated") or classes.get("simulated")
        if not isinstance(real_block, dict) or not isinstance(simulated_block, dict):
            raise KeyError(f"Expected 'real' and 'improved_simulated' class blocks in {path}.")
        return (
            list(real_block.get("spectra", [])),
            list(simulated_block.get("spectra", [])),
            dict(payload.get("metadata", {})),
        )

    if "real_spectra" in payload and "simulated_spectra" in payload:
        return (
            list(payload.get("real_spectra", [])),
            list(payload.get("simulated_spectra", [])),
            dict(payload.get("metadata", {})),
        )

    raise TypeError(f"Unsupported classification dill format in {path}.")


def extract_signal(
    spectrum: Any,
    *,
    signal_mode: str,
    start_channel: int,
    end_channel: int | None,
) -> np.ndarray:
    if getattr(spectrum, "energy_level", None) is None:
        raise ValueError(f"Spectrum {getattr(spectrum, 'name', '<unknown>')} has no energy_level.")

    if signal_mode not in {"counts", "normalized", "log_normalized"}:
        raise ValueError(f"Unsupported signal_mode '{signal_mode}'.")

    energy_level = spectrum.energy_level
    if signal_mode in {"normalized", "log_normalized"}:
        if "Normalized Counts" not in energy_level.columns:
            spectrum.normalize_counts()
            energy_level = spectrum.energy_level
        signal = energy_level["Normalized Counts"].to_numpy(dtype=np.float32)
    else:
        signal = energy_level["Counts"].to_numpy(dtype=np.float32)

    start = max(0, int(start_channel))
    stop = signal.shape[0] if end_channel is None else min(int(end_channel), signal.shape[0])
    signal = signal[start:stop]
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    signal = np.clip(signal, 0.0, None)
    if signal_mode == "log_normalized":
        signal = np.log1p(signal)
    return signal.astype(np.float32, copy=False)


def build_representation_from_signal(
    signal: np.ndarray,
    *,
    representation_mode: str,
    image_size: int,
    mtf_bins: int = 8,
) -> np.ndarray:
    if representation_mode == "gadf_gasf_mtf":
        return compute_time_series_image_stack(signal, image_size=image_size, mtf_bins=mtf_bins)
    if representation_mode == "gadf_only_repeated":
        gadf = compute_gadf(signal, image_size=image_size)
        return np.stack([gadf, gadf, gadf], axis=0).astype(np.float32)
    if representation_mode == "raw_signal_1d":
        return np.asarray(signal, dtype=np.float32)[None, :]
    raise ValueError(
        f"Unsupported representation_mode '{representation_mode}'. "
        "Expected one of ['gadf_gasf_mtf', 'gadf_only_repeated', 'raw_signal_1d']."
    )


@dataclass
class PreparedClassificationDataset:
    images: np.ndarray
    labels: np.ndarray
    sample_ids: list[str]
    metadata_rows: list[dict[str, object]]

    @property
    def class_counts(self) -> dict[str, int]:
        real_count = int(np.sum(self.labels == 0))
        simulated_count = int(np.sum(self.labels == 1))
        return {"real": real_count, "simulated": simulated_count}


def _resolve_simulated_paths(simulated_dills: Iterable[Path]) -> list[Path]:
    paths = [Path(path) for path in simulated_dills]
    if not paths:
        raise ValueError("At least one simulated dill path is required.")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing simulated dill files: {missing}")
    return paths


def _subsample_indices(indices: np.ndarray, target_count: int, rng: np.random.Generator) -> np.ndarray:
    if target_count >= indices.shape[0]:
        return indices.copy()
    return np.sort(rng.choice(indices, size=target_count, replace=False))


def _balance_indices(labels: np.ndarray, *, balance_mode: str, max_per_class: int | None, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    label_to_indices = {label: np.where(labels == label)[0] for label in np.unique(labels)}

    if balance_mode == "undersample":
        target_count = min(indices.shape[0] for indices in label_to_indices.values())
    elif balance_mode == "none":
        target_count = None
    else:
        raise ValueError(f"Unsupported balance_mode '{balance_mode}'.")

    selected: list[np.ndarray] = []
    for label, indices in sorted(label_to_indices.items()):
        label_target = indices.shape[0]
        if target_count is not None:
            label_target = min(label_target, target_count)
        if max_per_class is not None:
            label_target = min(label_target, int(max_per_class))
        selected.append(_subsample_indices(indices, label_target, rng))

    merged = np.concatenate(selected, axis=0)
    return np.sort(merged)


def build_real_vs_simulated_dataset_from_spectra(
    *,
    real_spectra: Iterable[Any],
    simulated_spectra: Iterable[Any],
    real_source_name: str = "real",
    simulated_source_name: str = "improved_simulated",
    real_origin: str = "in_memory",
    simulated_origin: str = "in_memory",
    extra_metadata: dict[str, object] | None = None,
    signal_mode: str = "log_normalized",
    start_channel: int = 120,
    end_channel: int | None = 12000,
    image_size: int = 64,
    representation_mode: str = "gadf_gasf_mtf",
    balance_mode: str = "undersample",
    max_per_class: int | None = None,
    seed: int = 42,
) -> PreparedClassificationDataset:
    images: list[np.ndarray] = []
    labels: list[int] = []
    sample_ids: list[str] = []
    metadata_rows: list[dict[str, object]] = []
    metadata = dict(extra_metadata or {})

    for label, source_name, spectra, origin in [
        (0, real_source_name, real_spectra, real_origin),
        (1, simulated_source_name, simulated_spectra, simulated_origin),
    ]:
        for spectrum in spectra:
            signal = extract_signal(
                spectrum,
                signal_mode=signal_mode,
                start_channel=start_channel,
                end_channel=end_channel,
            )
            representation = build_representation_from_signal(
                signal,
                representation_mode=representation_mode,
                image_size=image_size,
            )
            images.append(representation)
            labels.append(label)
            sample_name = str(
                getattr(spectrum, "name", getattr(spectrum, "_name", f"{source_name}_{len(sample_ids)}"))
            )
            sample_ids.append(sample_name)
            metadata_rows.append(
                {
                    "sample_id": sample_name,
                    "source": source_name,
                    "origin": origin,
                    "spectrum_type": str(getattr(spectrum, "spectrum_type", source_name)),
                    "representation_mode": representation_mode,
                    **metadata,
                }
            )

    image_array = np.stack(images, axis=0).astype(np.float32)
    label_array = np.asarray(labels, dtype=np.int64)
    selected_indices = _balance_indices(
        label_array,
        balance_mode=balance_mode,
        max_per_class=max_per_class,
        seed=seed,
    )

    return PreparedClassificationDataset(
        images=image_array[selected_indices],
        labels=label_array[selected_indices],
        sample_ids=[sample_ids[index] for index in selected_indices.tolist()],
        metadata_rows=[metadata_rows[index] for index in selected_indices.tolist()],
    )


def build_real_vs_simulated_dataset(
    *,
    real_dill: Path,
    simulated_dills: Iterable[Path],
    signal_mode: str = "log_normalized",
    start_channel: int = 120,
    end_channel: int | None = 12000,
    image_size: int = 64,
    representation_mode: str = "gadf_gasf_mtf",
    balance_mode: str = "undersample",
    max_per_class: int | None = None,
    seed: int = 42,
) -> PreparedClassificationDataset:
    real_spectra = load_spectrum_collection(Path(real_dill))
    simulated_paths = _resolve_simulated_paths(simulated_dills)
    simulated_spectra: list[Any] = []
    for path in simulated_paths:
        simulated_spectra.extend(load_spectrum_collection(path))
    return build_real_vs_simulated_dataset_from_spectra(
        real_spectra=real_spectra,
        simulated_spectra=simulated_spectra,
        real_source_name="real",
        simulated_source_name="simulated",
        real_origin=str(real_dill),
        simulated_origin=",".join(str(path) for path in simulated_paths),
        signal_mode=signal_mode,
        start_channel=start_channel,
        end_channel=end_channel,
        image_size=image_size,
        representation_mode=representation_mode,
        balance_mode=balance_mode,
        max_per_class=max_per_class,
        seed=seed,
    )


def build_real_vs_simulated_dataset_from_classification_dill(
    *,
    classification_dill: Path,
    signal_mode: str = "log_normalized",
    start_channel: int = 120,
    end_channel: int | None = 12000,
    image_size: int = 64,
    representation_mode: str = "gadf_gasf_mtf",
    balance_mode: str = "undersample",
    max_per_class: int | None = None,
    seed: int = 42,
) -> PreparedClassificationDataset:
    real_spectra, simulated_spectra, payload_metadata = load_classification_data_payload(Path(classification_dill))
    return build_real_vs_simulated_dataset_from_spectra(
        real_spectra=real_spectra,
        simulated_spectra=simulated_spectra,
        real_source_name="real",
        simulated_source_name="improved_simulated",
        real_origin=str(classification_dill),
        simulated_origin=str(classification_dill),
        extra_metadata={
            "classification_payload_format": payload_metadata.get("format", "classification_data_v1"),
        },
        signal_mode=signal_mode,
        start_channel=start_channel,
        end_channel=end_channel,
        image_size=image_size,
        representation_mode=representation_mode,
        balance_mode=balance_mode,
        max_per_class=max_per_class,
        seed=seed,
    )


def _stratified_partition(
    class_indices: np.ndarray,
    *,
    test_fraction: float,
    val_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = class_indices.shape[0]
    if count < 3:
        raise ValueError("Each class must contain at least three samples for train/val/test splitting.")

    test_count = int(round(count * test_fraction))
    test_count = min(max(test_count, 1), count - 2)
    remaining = count - test_count

    val_count = int(round(remaining * val_fraction))
    val_count = min(max(val_count, 1), remaining - 1)
    train_count = count - test_count - val_count
    if train_count <= 0:
        raise ValueError("Split fractions leave no training samples.")

    train = class_indices[:train_count]
    val = class_indices[train_count:train_count + val_count]
    test = class_indices[train_count + val_count:]
    return train, val, test


def stratified_split_indices(
    labels: np.ndarray,
    *,
    test_fraction: float,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    for label in sorted(np.unique(labels)):
        indices = np.where(labels == label)[0]
        shuffled = rng.permutation(indices)
        train, val, test = _stratified_partition(
            shuffled,
            test_fraction=test_fraction,
            val_fraction=val_fraction,
        )
        train_parts.append(train)
        val_parts.append(val)
        test_parts.append(test)

    train_indices = np.concatenate(train_parts, axis=0)
    val_indices = np.concatenate(val_parts, axis=0)
    test_indices = np.concatenate(test_parts, axis=0)
    return (
        np.sort(train_indices),
        np.sort(val_indices),
        np.sort(test_indices),
    )


class GADFImageDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray):
        self.images = torch.as_tensor(images, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.labels[index]
