from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from regression.data_pipeline.exports.writer import write_export_bundle
from regression.data_pipeline.pairing import build_real_simulated_pairs


def _record(sample_id: str, source: str, cl_value: float) -> dict[str, object]:
    counts = np.arange(8, dtype=np.float64)
    return {
        "sample_id": sample_id,
        "pair_id": None,
        "source": source,
        "stage": None,
        "counts": counts,
        "counts_log1p": np.log1p(counts),
        "peak_features": None,
        "peak_regions": None,
        "composition": np.array([cl_value, 100.0 - cl_value], dtype=np.float64),
        "composition_sigma": None,
        "metadata": {"live_time": 1200.0, "flux": 2.0e9},
    }


class PairingTests(unittest.TestCase):
    def test_metadata_aware_greedy_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            real_bundle = write_export_bundle(
                tmp_dir / "real",
                [_record("real::a", "real", 0.05), _record("real::b", "real", 0.15)],
                dataset_name="real_unit",
            )
            sim_bundle = write_export_bundle(
                tmp_dir / "sim",
                [_record("simulated::a", "simulated", 0.051), _record("simulated::b", "simulated", 0.149)],
                dataset_name="sim_unit",
            )
            pairs = build_real_simulated_pairs(real_bundle, sim_bundle, composition_distance_threshold=0.01)
            self.assertEqual(len(pairs), 2)
            self.assertEqual({pair.real_sample_id for pair in pairs}, {"real::a", "real::b"})


if __name__ == "__main__":
    unittest.main()
