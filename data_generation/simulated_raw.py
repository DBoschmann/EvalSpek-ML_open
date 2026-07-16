from __future__ import annotations

from dataclasses import dataclass
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from data_generation.data import load_spectrum_collection, save_dill_payload
from fecl.spectrum import spectrum as LegacySpectrum


SIMULATED_FILE_PATTERN = re.compile(
    r"^Fe(?P<fe>[-+0-9.eE]+)"
    r"Cl(?P<cl>[-+0-9.eE]+)"
    r"t(?P<live_time>[-+0-9.eE]+)"
    r"flux(?P<flux>[-+0-9.eE]+)"
    r"sim$"
)

COMPOSITION_INDEX_CL = 17
COMPOSITION_INDEX_FE = 26


@dataclass(frozen=True)
class SimulatedSpectrumMetadata:
    name: str
    raw_fe_fraction: float
    raw_cl_fraction: float
    live_time: float
    flux: float

    @property
    def weight(self) -> float:
        return self.raw_fe_fraction + self.raw_cl_fraction

    @property
    def composition_percent(self) -> tuple[float, float]:
        total = self.weight
        if total <= 0.0:
            raise ValueError(f"Spectrum '{self.name}' has non-positive total weight {total}.")
        cl_percent = 100.0 * self.raw_cl_fraction / total
        fe_percent = 100.0 * self.raw_fe_fraction / total
        return cl_percent, fe_percent


def parse_simulated_spectrum_name(name: str) -> SimulatedSpectrumMetadata:
    match = SIMULATED_FILE_PATTERN.fullmatch(name)
    if match is None:
        raise ValueError(
            f"Simulated spectrum name '{name}' does not match the expected "
            "'Fe<value>Cl<value>t<value>flux<value>sim' pattern."
        )
    return SimulatedSpectrumMetadata(
        name=name,
        raw_fe_fraction=float(match.group("fe")),
        raw_cl_fraction=float(match.group("cl")),
        live_time=float(match.group("live_time")),
        flux=float(match.group("flux")),
    )


def _load_simulated_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.loadtxt(path, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 2:
        raise ValueError(f"Expected a two-column simulated spectrum file at {path}, got shape {raw.shape}.")
    energy = np.asarray(raw[:, 0], dtype=np.float64)
    counts = np.asarray(raw[:, 1], dtype=np.float64)
    if energy.size == 0:
        raise ValueError(f"Simulated spectrum file {path} is empty.")
    if np.any(~np.isfinite(energy)) or np.any(~np.isfinite(counts)):
        raise ValueError(f"Simulated spectrum file {path} contains non-finite values.")
    if np.any(np.diff(energy) < 0.0):
        raise ValueError(f"Energy axis in {path} is not monotonically non-decreasing.")
    counts = np.clip(counts, 0.0, None)
    return energy, counts


def build_simulated_spectrum(path: Path) -> LegacySpectrum:
    resolved = Path(path)
    metadata = parse_simulated_spectrum_name(resolved.stem)
    energy, counts = _load_simulated_txt(resolved)
    cl_percent, fe_percent = metadata.composition_percent

    spec = LegacySpectrum()
    spec.name = metadata.name
    spec.live_time = metadata.live_time
    spec.flux = metadata.flux
    spec.weight = metadata.weight
    spec.date = None
    spec.files = [str(resolved), None, None]
    spec.spectrum_type = "simulated"
    spec.peaks = None
    spec.energy_level = pd.DataFrame(
        {
            "Energy": energy.astype(np.float32),
            "Counts": counts.astype(np.float32),
        }
    )
    spec.composition = pd.DataFrame(
        {
            "w%\nel/el": {
                COMPOSITION_INDEX_CL: cl_percent,
                COMPOSITION_INDEX_FE: fe_percent,
            },
            "sigma": {
                COMPOSITION_INDEX_CL: 0.0,
                COMPOSITION_INDEX_FE: 0.0,
            },
        }
    )
    spec.normalize_counts()
    return spec


def build_simulated_collection_from_directory(raw_dir: Path) -> list[LegacySpectrum]:
    resolved_dir = Path(raw_dir)
    txt_paths = sorted(resolved_dir.glob("*.txt"))
    if not txt_paths:
        raise FileNotFoundError(f"No simulated spectrum .txt files found in {resolved_dir}.")
    return [build_simulated_spectrum(path) for path in txt_paths]


def write_simulated_collection(raw_dir: Path, output_dill: Path) -> Path:
    spectra = build_simulated_collection_from_directory(raw_dir)
    return save_dill_payload(output_dill, spectra)


def merge_spectrum_collections(paths: Iterable[Path], *, output_dill: Path | None = None) -> tuple[list[object], dict[str, int]]:
    merged: list[object] = []
    counts_by_input: dict[str, int] = {}
    seen_names: dict[str, str] = {}
    for input_path in [Path(path) for path in paths]:
        spectra = load_spectrum_collection(input_path)
        counts_by_input[str(input_path)] = len(spectra)
        for spec in spectra:
            sample_name = str(getattr(spec, "name", "")).strip()
            if not sample_name:
                raise ValueError(f"Spectrum from {input_path} is missing a non-empty 'name' attribute.")
            previous_input = seen_names.get(sample_name)
            if previous_input is not None:
                raise ValueError(
                    f"Duplicate simulated spectrum name '{sample_name}' encountered in both "
                    f"{previous_input} and {input_path}."
                )
            seen_names[sample_name] = str(input_path)
            merged.append(spec)
    if output_dill is not None:
        save_dill_payload(output_dill, merged)
    return merged, counts_by_input
