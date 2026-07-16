from __future__ import annotations

import inspect
import json
import sys
import types
from pathlib import Path
from typing import Any

import dill
import numpy as np
import pandas as pd

from regression.data_pipeline.exports.records import CanonicalSampleRecord
from regression.features.counts import ensure_length
from regression.features.peaklist import extract_peak_feature_vector
from regression.features.regions import build_spectrum_peak_probability_mask, load_peak_probability_prior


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


def _extract_spectra(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if hasattr(payload, "original_spectra_list"):
        return list(payload.original_spectra_list)
    raise TypeError(f"Unsupported dill payload type for spectrum export: {type(payload)!r}")


def _coerce_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_coerce_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_coerce_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _coerce_jsonable(item) for key, item in value.items()}
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except TypeError:
            pass
    if isinstance(value, np.generic):
        return value.item()
    return value


def _base_metadata(spec: Any) -> dict[str, Any]:
    files = getattr(spec, "files", None)
    return {
        "name": getattr(spec, "name", None),
        "live_time": float(getattr(spec, "live_time", 0.0)),
        "flux": float(getattr(spec, "flux", 0.0)),
        "weight": float(getattr(spec, "weight", 0.0)),
        "date": _coerce_jsonable(getattr(spec, "date", None)),
        "files": _coerce_jsonable(files),
        "spectrum_type": getattr(spec, "spectrum_type", None),
    }


def spectrum_to_record(
    spec: Any,
    *,
    source: str,
    counts_length: int = 16384,
    peak_top_k: int = 32,
) -> CanonicalSampleRecord:
    column = "Normalized Counts" if "Normalized Counts" in spec.energy_level.columns else "Counts"
    counts = ensure_length(spec.energy_level[column].to_numpy(dtype=np.float64), counts_length)
    composition = np.array(
        [
            float(spec.composition.loc[17, "w%\nel/el"]),
            float(spec.composition.loc[26, "w%\nel/el"]),
        ],
        dtype=np.float64,
    )
    sigma = None
    if "sigma" in spec.composition.columns:
        sigma = np.array(
            [
                float(spec.composition.loc[17, "sigma"]),
                float(spec.composition.loc[26, "sigma"]),
            ],
            dtype=np.float64,
        )

    sample_name = getattr(spec, "name", None) or f"{source}_{id(spec)}"
    sample_id = f"{source}::{sample_name}"
    peak_prior = load_peak_probability_prior()
    return {
        "sample_id": sample_id,
        "pair_id": None,
        "source": source,
        "stage": None,
        "counts": counts,
        "counts_log1p": np.log1p(np.clip(counts, a_min=0.0, a_max=None)),
        "peak_features": extract_peak_feature_vector(getattr(spec, "peaks", None), top_k=peak_top_k),
        "peak_regions": build_spectrum_peak_probability_mask(spec, counts_length=counts_length, peak_prior=peak_prior),
        "composition": composition,
        "composition_sigma": sigma,
        "metadata": _base_metadata(spec),
    }


def dill_spectra_to_records(
    dill_path: Path,
    *,
    source: str,
    counts_length: int = 16384,
    peak_top_k: int = 32,
) -> list[CanonicalSampleRecord]:
    payload = _extract_spectra(load_dill_payload(dill_path))
    records = [
        spectrum_to_record(spec, source=source, counts_length=counts_length, peak_top_k=peak_top_k)
        for spec in payload
    ]
    for record in records:
        record["metadata"]["origin_dill"] = str(dill_path)
    return records


def synthetic_npz_to_records(npz_path: Path) -> tuple[list[CanonicalSampleRecord], dict[str, Any]]:
    try:
        from synthetic_v2.schema import load_payload as load_synthetic_payload
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "synthetic_v2 is required only for synthetic NPZ export paths. "
            "Dill-based exports can run without it."
        ) from exc
    payload = load_synthetic_payload(npz_path)
    provenance = json.loads(str(payload["provenance_json"].item()))
    stage_id = str(payload["stage_id"].item())
    stage_num = int(stage_id[1:])
    profile = str(payload["profile"].item())
    counts = np.asarray(payload["spectra_raw"], dtype=np.float64)
    counts_log1p = np.asarray(payload["spectra_log1p"], dtype=np.float64)
    compositions = np.asarray(payload["targets_comp"], dtype=np.float64)
    sample_meta = np.asarray(payload["sample_meta"], dtype=np.float64)

    records: list[CanonicalSampleRecord] = []
    handle = npz_path.stem
    for index in range(counts.shape[0]):
        sample_id = f"synthetic::{stage_id}::{profile}::{handle}::{index:05d}"
        records.append(
            {
                "sample_id": sample_id,
                "pair_id": None,
                "source": "synthetic",
                "stage": stage_num,
                "counts": counts[index],
                "counts_log1p": counts_log1p[index],
                "peak_features": None,
                "peak_regions": None,
                "composition": compositions[index],
                "composition_sigma": None,
                "metadata": {
                    "stage_id": stage_id,
                    "profile": profile,
                    "handle": handle,
                    "sample_index": index,
                    "sample_meta": sample_meta[index].tolist(),
                    "origin_npz": str(npz_path),
                },
            }
        )

    extras = {
        "stage_id": stage_id,
        "profile": profile,
        "component_names": np.asarray(payload["component_names"]).astype(str).tolist(),
        "effect_names": np.asarray(payload["effect_names"]).astype(str).tolist(),
        "provenance": provenance,
    }
    return records, extras
