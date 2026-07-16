from __future__ import annotations

import numpy as np


class spectrum:
    """Minimal compatibility shim for legacy dill payloads.

    Old cached spectra were serialized from ``fecl.spectrum.spectrum``.
    The current workspace does not ship the original package, but the
    downstream code only relies on the unpickled object attributes plus
    ``normalize_counts()``.
    """

    def normalize_counts(self) -> None:
        if getattr(self, "energy_level", None) is None:
            raise ValueError("Spectrum has no energy_level table.")

        table = self.energy_level
        if "Counts" in table.columns:
            counts = table["Counts"].to_numpy(dtype=np.float64)
        else:
            counts = np.zeros(len(table), dtype=np.float64)
        counts = np.nan_to_num(counts, nan=0.0, posinf=0.0, neginf=0.0)
        counts = np.clip(counts, 0.0, None)
        table["Normalized Counts"] = counts.astype(np.float32)

        optional_columns = {
            "Background": "Normalized Background",
            "Max_counts": "Normalized Max_counts",
            "Min_counts": "Normalized Min_counts",
        }
        for source_name, target_name in optional_columns.items():
            if source_name not in table.columns:
                continue
            values = table[source_name].to_numpy(dtype=np.float64)
            values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
            table[target_name] = np.clip(values, 0.0, None).astype(np.float32)

        total = float(np.sum(table["Normalized Counts"].to_numpy(dtype=np.float64)))
        self.total_normalized_counts = total
        if total > 0:
            table["Normalized Relative Counts"] = (
                table["Normalized Counts"].to_numpy(dtype=np.float64) / total
            ).astype(np.float32)
        else:
            table["Normalized Relative Counts"] = np.zeros(len(table), dtype=np.float32)


class Spectrum(spectrum):
    pass
