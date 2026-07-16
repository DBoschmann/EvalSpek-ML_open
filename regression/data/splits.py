from __future__ import annotations

from pathlib import Path
from typing import Sequence

from regression.data_pipeline.split_utils import build_holdout_split, build_kfold_splits
from regression.data.loaders import LoadedDataset
from regression.data.manifests import write_manifest
from regression.utils.paths import SPLIT_MANIFESTS_DIR, ensure_dir
from stability_splits import build_fixed_test_split_ids
import numpy as np


def write_holdout_manifest(dataset: LoadedDataset, *, manifest_name: str, test_fraction: float, seed: int) -> Path:
    ensure_dir(SPLIT_MANIFESTS_DIR)
    sample_ids = [row["sample_id"] for row in dataset.metadata_rows]
    split = build_holdout_split(sample_ids, test_fraction=test_fraction, seed=seed)
    path = SPLIT_MANIFESTS_DIR / f"{manifest_name}.json"
    write_manifest(path, {"type": "holdout", "seed": seed, "test_fraction": test_fraction, "splits": split})
    return path


def write_kfold_manifest(dataset: LoadedDataset, *, manifest_name: str, n_splits: int, seed: int) -> Path:
    ensure_dir(SPLIT_MANIFESTS_DIR)
    sample_ids = [row["sample_id"] for row in dataset.metadata_rows]
    splits = build_kfold_splits(sample_ids, n_splits=n_splits, seed=seed)
    path = SPLIT_MANIFESTS_DIR / f"{manifest_name}.json"
    write_manifest(path, {"type": "kfold", "seed": seed, "n_splits": n_splits, "splits": splits})
    return path


def write_train_val_test_manifest(
    dataset: LoadedDataset,
    *,
    manifest_name: str,
    test_fraction: float,
    validation_fraction: float,
    seed: int,
) -> Path:
    ensure_dir(SPLIT_MANIFESTS_DIR)
    sample_ids = [row["sample_id"] for row in dataset.metadata_rows]
    if len(sample_ids) < 3:
        raise ValueError("At least 3 samples are required for a train/validation/test split.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(np.arange(len(sample_ids), dtype=np.int64))
    test_count = max(1, int(round(len(sample_ids) * test_fraction)))
    remaining = len(sample_ids) - test_count
    validation_count = max(1, int(round(remaining * validation_fraction)))
    if remaining - validation_count <= 0:
        validation_count = max(1, remaining // 2)
    train_count = len(sample_ids) - test_count - validation_count
    if train_count <= 0:
        raise ValueError("Split fractions leave no training samples.")

    train_idx = indices[:train_count]
    val_idx = indices[train_count : train_count + validation_count]
    test_idx = indices[train_count + validation_count :]

    payload = {
        "type": "train_val_test",
        "seed": seed,
        "test_fraction": test_fraction,
        "validation_fraction": validation_fraction,
        "splits": {
            "train": [sample_ids[index] for index in train_idx.tolist()],
            "validation": [sample_ids[index] for index in val_idx.tolist()],
            "test": [sample_ids[index] for index in test_idx.tolist()],
        },
    }
    path = SPLIT_MANIFESTS_DIR / f"{manifest_name}.json"
    write_manifest(path, payload)
    return path


def write_fixed_test_train_val_manifest(
    dataset: LoadedDataset,
    *,
    manifest_name: str,
    test_fraction: float,
    validation_fraction: float,
    test_seed: int,
    validation_seed: int,
    excluded_test_sample_ids: Sequence[str] | None = None,
) -> Path:
    ensure_dir(SPLIT_MANIFESTS_DIR)
    sample_ids = [row["sample_id"] for row in dataset.metadata_rows]
    excluded_test_ids = [str(sample_id) for sample_id in (excluded_test_sample_ids or [])]
    duplicate_exclusions = sorted({sample_id for sample_id in excluded_test_ids if excluded_test_ids.count(sample_id) > 1})
    if duplicate_exclusions:
        raise ValueError(f"Duplicate excluded test sample IDs: {duplicate_exclusions}")
    missing_exclusions = sorted(set(excluded_test_ids).difference(str(sample_id) for sample_id in sample_ids))
    if missing_exclusions:
        raise ValueError(f"Excluded test sample IDs are not present in the dataset: {missing_exclusions}")
    splits = build_fixed_test_split_ids(
        sample_ids,
        test_fraction=test_fraction,
        validation_fraction=validation_fraction,
        test_seed=test_seed,
        validation_seed=validation_seed,
    )
    if excluded_test_ids:
        selected_test_ids = set(splits["test"])
        not_in_test = sorted(set(excluded_test_ids).difference(selected_test_ids))
        if not_in_test:
            raise ValueError(
                "Excluded test sample IDs are present in the dataset but not in the generated test split: "
                f"{not_in_test}"
            )
        excluded_set = set(excluded_test_ids)
        splits["test"] = [sample_id for sample_id in splits["test"] if sample_id not in excluded_set]
    payload = {
        "type": "train_val_test_fixed_test",
        "test_seed": int(test_seed),
        "validation_seed": int(validation_seed),
        "test_fraction": float(test_fraction),
        "validation_fraction": float(validation_fraction),
        "excluded_test_sample_ids": excluded_test_ids,
        "splits": splits,
    }
    path = SPLIT_MANIFESTS_DIR / f"{manifest_name}.json"
    write_manifest(path, payload)
    return path
