from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExportConfig:
    counts_length: int = 16384
    peak_top_k: int = 32
    composition_elements: tuple[int, int] = (17, 26)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PairingConfig:
    live_time_tolerance: float = 1e-6
    flux_tolerance: float = 1e-3
    composition_distance_threshold: float = 0.1

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SplitConfig:
    test_fraction: float = 0.2
    validation_fraction: float = 0.1
    random_seed: int = 42

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
