from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from regression.data_pipeline.exports.writer import load_export_bundle, write_export_bundle
from regression.data.loaders import load_exported_dataset


def _record(sample_id: str, source: str) -> dict[str, object]:
    counts = np.arange(8, dtype=np.float64)
    return {
        "sample_id": sample_id,
        "pair_id": None,
        "source": source,
        "stage": None,
        "counts": counts,
        "counts_log1p": np.log1p(counts),
        "peak_features": np.ones(6, dtype=np.float64),
        "peak_regions": np.zeros(8, dtype=np.int8),
        "composition": np.array([1.0, 99.0], dtype=np.float64),
        "composition_sigma": np.array([0.1, 0.2], dtype=np.float64),
        "metadata": {"live_time": 1.0, "flux": 1.0},
    }


class ExportBundleTests(unittest.TestCase):
    def test_round_trip_and_feature_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            bundle_dir = Path(tmp_dir_name) / "bundle"
            write_export_bundle(
                bundle_dir,
                [_record("real::0", "real"), _record("real::1", "real")],
                dataset_name="unit_test",
            )
            bundle = load_export_bundle(bundle_dir)
            self.assertEqual(len(bundle), 2)
            self.assertEqual(bundle.arrays["counts"].shape, (2, 8))

            dataset = load_exported_dataset(bundle_dir, feature_mode="counts_peak_fused")
            self.assertEqual(dataset.inputs.shape, (2, 14))
            self.assertEqual(dataset.targets.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
