from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from regression.features.regions import build_peak_probability_mask


class PeakRegionTests(unittest.TestCase):
    def test_peak_probability_mask_is_normalized_and_peak_sensitive(self) -> None:
        counts = np.zeros(128, dtype=np.float64)
        counts[40] = 100.0
        counts[41] = 60.0
        counts[90] = 80.0
        energy_axis = np.linspace(0.0, 127.0, 128, dtype=np.float64)
        peaks = pd.DataFrame(
            {
                "ENERGY": [40.0, 90.0],
                "COUNTS": [100.0, 80.0],
                "SLIM": [1.5, 2.0],
            }
        )

        mask = build_peak_probability_mask(counts, energy_axis=energy_axis, peaks=peaks)

        self.assertEqual(mask.shape, (128,))
        self.assertGreaterEqual(float(mask.min()), 0.0)
        self.assertLessEqual(float(mask.max()), 1.0)
        self.assertGreater(float(mask[40]), float(mask[10]))
        self.assertGreater(float(mask[90]), float(mask[10]))


if __name__ == "__main__":
    unittest.main()
