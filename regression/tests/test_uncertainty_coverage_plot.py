from __future__ import annotations

import unittest

from regression.evaluation.plot_uncertainty_coverage import build_bar_rows


class UncertaintyCoveragePlotTests(unittest.TestCase):
    def test_build_bar_rows_groups_sigma_values_by_algorithm_and_scenario(self) -> None:
        rows = [
            {
                "algorithm": "ridge",
                "scenario": "real_only",
                "sigma_multiplier": "1.0",
                "all_components_within_fraction": "0.1",
            },
            {
                "algorithm": "ridge",
                "scenario": "real_only",
                "sigma_multiplier": "2.0",
                "all_components_within_fraction": "0.2",
            },
            {
                "algorithm": "ridge",
                "scenario": "real_only",
                "sigma_multiplier": "3.0",
                "all_components_within_fraction": "0.3",
            },
            {
                "algorithm": "transformer_vae",
                "scenario": "simulated_pretrain_real_finetune",
                "sigma_multiplier": "1.0",
                "all_components_within_fraction": "0.4",
            },
        ]

        grouped = build_bar_rows(rows)

        self.assertEqual(len(grouped), 2)
        self.assertEqual(grouped[0].algorithm, "ridge")
        self.assertEqual(grouped[0].scenario, "real_only")
        self.assertEqual(grouped[0].sigma_to_fraction["1.0"], 0.1)
        self.assertEqual(grouped[0].sigma_to_fraction["2.0"], 0.2)
        self.assertEqual(grouped[0].sigma_to_fraction["3.0"], 0.3)


if __name__ == "__main__":
    unittest.main()
