from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from regression.evaluation.uncertainty_coverage import (
    compute_uncertainty_coverage,
    select_all_algorithm_targets,
    select_category_winners,
)
from regression.visualization.studies import BestTrialRecord


def _record(*, scenario: str, algorithm: str, test_composition_mse: float) -> BestTrialRecord:
    return BestTrialRecord(
        scenario=scenario,
        algorithm=algorithm,
        metric_name="composition_mse",
        study_name=f"{scenario}__{algorithm}",
        objective=test_composition_mse,
        val_selected_metric_value=test_composition_mse,
        test_selected_metric_value=test_composition_mse,
        val_composition_mse=test_composition_mse,
        test_composition_mse=test_composition_mse,
        validation_metrics={"composition_mse": test_composition_mse},
        test_metrics={"composition_mse": test_composition_mse},
        path=Path(f"/tmp/{scenario}__{algorithm}/best_trial.json"),
        source_root=Path("/tmp/studies"),
        source_root_name="studies",
    )


class UncertaintyCoverageTests(unittest.TestCase):
    def test_compute_uncertainty_coverage_counts_per_component_and_per_sample(self) -> None:
        targets = np.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        predictions = np.asarray([[1.1, 2.1], [2.3, 4.6], [5.6, 6.0]], dtype=np.float32)
        sigma = np.asarray([[0.2, 0.2], [0.5, 0.5], [0.5, 0.1]], dtype=np.float32)

        coverage = compute_uncertainty_coverage(targets, predictions, sigma, sigma_multiplier=1.0)

        np.testing.assert_array_equal(coverage["per_component_count"], np.asarray([1, 2], dtype=np.int64))
        np.testing.assert_allclose(coverage["per_component_fraction"], np.asarray([1 / 3, 2 / 3], dtype=np.float64))
        self.assertEqual(coverage["all_components_count"], 1)
        self.assertAlmostEqual(coverage["all_components_fraction"], 1 / 3)

    def test_select_category_winners_uses_best_record_in_each_group(self) -> None:
        records = [
            _record(scenario="real_only", algorithm="ridge", test_composition_mse=0.10),
            _record(scenario="real_only", algorithm="transformer_vae", test_composition_mse=0.20),
            _record(scenario="improved_simulated_mixed_real_train", algorithm="dual_head_split_latent", test_composition_mse=0.15),
            _record(scenario="simulated_pretrain_real_finetune", algorithm="mlp_regressor", test_composition_mse=0.30),
        ]

        winners = select_category_winners(
            records,
            categories=["overall", "regression_only", "regression_plus_reconstruction"],
        )

        by_category = {winner.label: winner.record.algorithm for winner in winners}
        self.assertEqual(by_category["overall"], "ridge")
        self.assertEqual(by_category["regression_only"], "ridge")
        self.assertEqual(by_category["regression_plus_reconstruction"], "dual_head_split_latent")

    def test_select_all_algorithm_targets_uses_best_record_per_algorithm(self) -> None:
        records = [
            _record(scenario="real_only", algorithm="ridge", test_composition_mse=0.20),
            _record(scenario="simulated_pretrain_real_finetune", algorithm="ridge", test_composition_mse=0.10),
            _record(scenario="real_only", algorithm="transformer_vae", test_composition_mse=0.30),
            _record(scenario="improved_simulated_mixed_real_train", algorithm="dual_head_split_latent", test_composition_mse=0.15),
        ]

        targets = select_all_algorithm_targets(records)

        by_algorithm = {target.record.algorithm: target for target in targets}
        self.assertEqual(len(by_algorithm), 3)
        self.assertEqual(by_algorithm["ridge"].record.scenario, "simulated_pretrain_real_finetune")
        self.assertEqual(by_algorithm["transformer_vae"].selection_group, "algorithm")
        self.assertEqual(by_algorithm["dual_head_split_latent"].label, "dual_head_split_latent")


if __name__ == "__main__":
    unittest.main()
