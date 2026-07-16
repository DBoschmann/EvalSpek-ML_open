from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from regression.visualization.reconstruction_plots import resolve_manifest_indices


class ReconstructionPlotTests(unittest.TestCase):
    def test_resolve_manifest_indices_returns_ordered_indices(self) -> None:
        metadata_rows = [
            {"sample_id": "real::a"},
            {"sample_id": "real::b"},
            {"sample_id": "real::c"},
        ]

        indices = resolve_manifest_indices(
            metadata_rows,
            ["real::c", "real::a"],
            scenario="real_only",
            manifest_path=Path("/tmp/manifest.json"),
            bundle_dir=Path("/tmp/bundle"),
        )

        np.testing.assert_array_equal(indices, np.asarray([2, 0], dtype=np.int64))

    def test_resolve_manifest_indices_raises_informative_error(self) -> None:
        metadata_rows = [{"sample_id": "real::a"}]

        with self.assertRaisesRegex(
            ValueError,
            "scenario 'improved_simulated_mixed_real_train'.*First missing ids: real::1",
        ):
            resolve_manifest_indices(
                metadata_rows,
                ["real::1"],
                scenario="improved_simulated_mixed_real_train",
                manifest_path=Path("/tmp/manifest.json"),
                bundle_dir=Path("/tmp/bundle"),
            )


if __name__ == "__main__":
    unittest.main()
