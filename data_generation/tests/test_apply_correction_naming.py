from __future__ import annotations

from pathlib import Path
import unittest

from data_generation.apply_correction import corrected_dill_output_path


class ApplyCorrectionNamingTests(unittest.TestCase):
    def test_trial_tag_replaces_repeated_improved_prefix(self) -> None:
        output_path = corrected_dill_output_path(
            Path(
                "iteration_26/corrected_root/"
                "improved_improved_improved_improved_data_sim_root.dill"
            ),
            Path("iteration_27/corrected_root"),
            output_name_tag="trial_0001",
        )

        self.assertEqual(
            Path("iteration_27/corrected_root/trial_0001_data_sim_root.dill"),
            output_path,
        )

    def test_trial_tag_replaces_previous_trial_tag_chain(self) -> None:
        output_path = corrected_dill_output_path(
            Path(
                "iteration_47/corrected_root/"
                "trial_0002_trial_0001_trial_0004_data_sim_root.dill"
            ),
            Path("iteration_48/corrected_root"),
            output_name_tag="trial_0004",
        )

        self.assertEqual(
            Path("iteration_48/corrected_root/trial_0004_data_sim_root.dill"),
            output_path,
        )

    def test_default_tag_preserves_standalone_improved_name_without_compounding(self) -> None:
        output_path = corrected_dill_output_path(
            Path("older_run/improved_data_sim_root.dill"),
            Path("new_run"),
        )

        self.assertEqual(Path("new_run/improved_data_sim_root.dill"), output_path)

    def test_rejects_path_like_output_name_tag(self) -> None:
        with self.assertRaises(ValueError):
            corrected_dill_output_path(
                Path("data_sim_root.dill"),
                Path("new_run"),
                output_name_tag="../trial_0001",
            )


if __name__ == "__main__":
    unittest.main()
