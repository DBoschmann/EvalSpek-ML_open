from __future__ import annotations

import numpy as np


def build_holdout_split(sample_ids: list[str], *, test_fraction: float, seed: int) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(np.arange(len(sample_ids), dtype=np.int64))
    test_count = max(1, int(round(len(sample_ids) * test_fraction)))
    test_index = indices[:test_count]
    train_index = indices[test_count:]
    return {
        "train": [sample_ids[index] for index in train_index.tolist()],
        "test": [sample_ids[index] for index in test_index.tolist()],
    }


def build_kfold_splits(sample_ids: list[str], *, n_splits: int, seed: int, shuffle: bool = True) -> list[dict[str, list[str]]]:
    if n_splits <= 1:
        raise ValueError("n_splits must be greater than 1.")
    indices = np.arange(len(sample_ids), dtype=np.int64)
    if shuffle:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(indices)

    fold_sizes = np.full(n_splits, len(sample_ids) // n_splits, dtype=np.int64)
    fold_sizes[: len(sample_ids) % n_splits] += 1
    folds: list[dict[str, list[str]]] = []
    start = 0
    for fold_size in fold_sizes.tolist():
        stop = start + fold_size
        validation_index = indices[start:stop]
        train_index = np.concatenate([indices[:start], indices[stop:]], axis=0)
        folds.append(
            {
                "train": [sample_ids[index] for index in train_index.tolist()],
                "validation": [sample_ids[index] for index in validation_index.tolist()],
            }
        )
        start = stop
    return folds
