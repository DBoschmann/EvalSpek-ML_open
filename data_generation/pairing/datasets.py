from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from data_generation.data import extract_composition, load_dill_payload, load_pair_bundle


def load_pair_mapping(pair_dill: Path) -> dict[str, tuple[Any, Any]]:
    payload = load_dill_payload(pair_dill)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected pair mapping dict in {pair_dill}, got {type(payload)!r}")
    return payload


def validate_pair_mapping(pair_dill: Path, *, composition_tolerance: float = 1e-5) -> dict[str, object]:
    payload = load_pair_mapping(pair_dill)
    invalid_pairs: list[dict[str, object]] = []
    for pair_id, pair in sorted(payload.items()):
        if not isinstance(pair, tuple) or len(pair) != 2:
            invalid_pairs.append({"pair_id": str(pair_id), "reason": "not_a_pair_tuple"})
            continue
        real_spec, sim_spec = pair
        real_comp = extract_composition(real_spec)
        sim_comp = extract_composition(sim_spec)
        composition_distance = float(np.max(np.abs(real_comp - sim_comp)))
        if composition_distance > composition_tolerance:
            invalid_pairs.append(
                {
                    "pair_id": str(pair_id),
                    "reason": "composition_mismatch",
                    "composition_distance": composition_distance,
                }
            )

    return {
        "pair_dill": str(pair_dill),
        "n_pairs": len(payload),
        "n_invalid_pairs": len(invalid_pairs),
        "invalid_pairs": invalid_pairs,
        "is_valid": len(invalid_pairs) == 0,
    }


def load_validated_pair_bundle(
    pair_dill: Path,
    *,
    counts_length: int = 2**14,
    max_pairs: int | None = None,
    seed: int = 42,
    composition_tolerance: float = 1e-5,
    excluded_pair_ids: set[str] | None = None,
) -> tuple[dict[str, object], object]:
    report = validate_pair_mapping(pair_dill, composition_tolerance=composition_tolerance)
    if not report["is_valid"]:
        raise ValueError(f"Pair mapping validation failed for {pair_dill}: {report['n_invalid_pairs']} invalid pairs.")
    bundle = load_pair_bundle(
        pair_dill,
        counts_length=counts_length,
        max_pairs=max_pairs,
        seed=seed,
        excluded_pair_ids=excluded_pair_ids,
    )
    return report, bundle
