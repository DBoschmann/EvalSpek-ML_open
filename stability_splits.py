from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class FixedTestSplitIndices:
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray


def _resolve_split_counts(
    n_items: int,
    *,
    test_fraction: float,
    validation_fraction: float,
) -> tuple[int, int]:
    if n_items < 3:
        raise ValueError("At least 3 samples are required for a train/validation/test split.")
    test_count = min(max(int(round(n_items * test_fraction)), 1), n_items - 2)
    remaining = n_items - test_count
    validation_count = min(max(int(round(remaining * validation_fraction)), 1), remaining - 1)
    train_count = n_items - test_count - validation_count
    if train_count <= 0:
        raise ValueError("Split fractions leave no training samples.")
    return test_count, validation_count


def build_fixed_test_split_indices(
    n_items: int,
    *,
    test_fraction: float,
    validation_fraction: float,
    test_seed: int,
    validation_seed: int,
) -> FixedTestSplitIndices:
    test_count, validation_count = _resolve_split_counts(
        n_items,
        test_fraction=test_fraction,
        validation_fraction=validation_fraction,
    )
    base_indices = np.arange(n_items, dtype=np.int64)
    test_rng = np.random.default_rng(test_seed)
    shuffled = test_rng.permutation(base_indices)
    test_indices = np.sort(shuffled[:test_count])
    remaining_indices = np.sort(shuffled[test_count:])

    validation_rng = np.random.default_rng(validation_seed)
    validation_order = validation_rng.permutation(np.arange(remaining_indices.shape[0], dtype=np.int64))
    shuffled_remaining = remaining_indices[validation_order]
    validation_indices = np.sort(shuffled_remaining[:validation_count])
    train_indices = np.sort(shuffled_remaining[validation_count:])
    return FixedTestSplitIndices(
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
    )


def build_fixed_test_split_ids(
    sample_ids: Sequence[str],
    *,
    test_fraction: float,
    validation_fraction: float,
    test_seed: int,
    validation_seed: int,
) -> dict[str, list[str]]:
    split = build_fixed_test_split_indices(
        len(sample_ids),
        test_fraction=test_fraction,
        validation_fraction=validation_fraction,
        test_seed=test_seed,
        validation_seed=validation_seed,
    )
    sample_id_list = [str(sample_id) for sample_id in sample_ids]
    return {
        "train": [sample_id_list[index] for index in split.train_indices.tolist()],
        "validation": [sample_id_list[index] for index in split.validation_indices.tolist()],
        "test": [sample_id_list[index] for index in split.test_indices.tolist()],
    }
