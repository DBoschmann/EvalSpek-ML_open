from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from regression.data.splits import write_fixed_test_train_val_manifest
from stability_splits import build_fixed_test_split_ids, build_fixed_test_split_indices


class StabilitySplitTests(unittest.TestCase):
    def test_fixed_test_split_keeps_test_members_constant_across_validation_seeds(self) -> None:
        sample_ids = [f"sample::{idx}" for idx in range(12)]
        first = build_fixed_test_split_ids(
            sample_ids,
            test_fraction=0.25,
            validation_fraction=0.25,
            test_seed=42,
            validation_seed=101,
        )
        second = build_fixed_test_split_ids(
            sample_ids,
            test_fraction=0.25,
            validation_fraction=0.25,
            test_seed=42,
            validation_seed=202,
        )
        self.assertEqual(first["test"], second["test"])
        self.assertNotEqual(first["validation"], second["validation"])

    def test_fixed_test_split_indices_partition_the_dataset(self) -> None:
        split = build_fixed_test_split_indices(
            15,
            test_fraction=0.2,
            validation_fraction=0.25,
            test_seed=42,
            validation_seed=101,
        )
        combined = set(split.train_indices.tolist()) | set(split.validation_indices.tolist()) | set(split.test_indices.tolist())
        self.assertEqual(combined, set(range(15)))
        self.assertTrue(set(split.train_indices.tolist()).isdisjoint(split.validation_indices.tolist()))
        self.assertTrue(set(split.train_indices.tolist()).isdisjoint(split.test_indices.tolist()))
        self.assertTrue(set(split.validation_indices.tolist()).isdisjoint(split.test_indices.tolist()))

    def test_fixed_test_manifest_drops_explicit_test_ids(self) -> None:
        sample_ids = [f"sample::{idx}" for idx in range(20)]
        split = build_fixed_test_split_ids(
            sample_ids,
            test_fraction=0.25,
            validation_fraction=0.25,
            test_seed=42,
            validation_seed=101,
        )
        dropped_sample_id = split["test"][0]
        dataset = type("DatasetLike", (), {"metadata_rows": [{"sample_id": sample_id} for sample_id in sample_ids]})()
        with tempfile.TemporaryDirectory() as tmp_dir, patch(
            "regression.data.splits.SPLIT_MANIFESTS_DIR",
            Path(tmp_dir),
        ):
            path = write_fixed_test_train_val_manifest(
                dataset,
                manifest_name="drop_test_id",
                test_fraction=0.25,
                validation_fraction=0.25,
                test_seed=42,
                validation_seed=101,
                excluded_test_sample_ids=[dropped_sample_id],
            )
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(payload["excluded_test_sample_ids"], [dropped_sample_id])
        self.assertNotIn(dropped_sample_id, payload["splits"]["test"])
        self.assertNotIn(dropped_sample_id, payload["splits"]["train"])
        self.assertNotIn(dropped_sample_id, payload["splits"]["validation"])
        self.assertEqual(len(payload["splits"]["test"]), len(split["test"]) - 1)

    def test_fixed_test_manifest_rejects_ids_not_in_generated_test_split(self) -> None:
        sample_ids = [f"sample::{idx}" for idx in range(20)]
        split = build_fixed_test_split_ids(
            sample_ids,
            test_fraction=0.25,
            validation_fraction=0.25,
            test_seed=42,
            validation_seed=101,
        )
        non_test_sample_id = next(sample_id for sample_id in sample_ids if sample_id not in set(split["test"]))
        dataset = type("DatasetLike", (), {"metadata_rows": [{"sample_id": sample_id} for sample_id in sample_ids]})()
        with tempfile.TemporaryDirectory() as tmp_dir, patch(
            "regression.data.splits.SPLIT_MANIFESTS_DIR",
            Path(tmp_dir),
        ):
            with self.assertRaisesRegex(ValueError, "not in the generated test split"):
                write_fixed_test_train_val_manifest(
                    dataset,
                    manifest_name="bad_drop_test_id",
                    test_fraction=0.25,
                    validation_fraction=0.25,
                    test_seed=42,
                    validation_seed=101,
                    excluded_test_sample_ids=[non_test_sample_id],
                )


if __name__ == "__main__":
    unittest.main()
