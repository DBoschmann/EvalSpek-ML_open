from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from regression.data.dataset_registry import DatasetRegistry
from regression.data.dataset_specs import DatasetSpec
from regression.data.scenarios import (
    REGRESSION_AND_RECONSTRUCTION_ALGORITHMS,
    REGRESSION_ONLY_ALGORITHMS,
    default_regression_scenarios,
    resolve_scenario,
)


class RegressionScenarioTests(unittest.TestCase):
    def test_default_scenarios_have_expected_names(self) -> None:
        names = [scenario.name for scenario in default_regression_scenarios()]
        self.assertEqual(
            names,
            [
                "real_only",
                "simulated_pretrain_real_finetune",
                "improved_simulated_pretrain_real_finetune",
                "improved_simulated_mixed_real_train",
                "improved_simulated_v2_plus_v3_pretrain_real_finetune",
                "improved_simulated_v2_plus_v3_mixed_real_train",
            ],
        )

    def test_algorithm_groups_are_disjoint(self) -> None:
        self.assertTrue(set(REGRESSION_ONLY_ALGORITHMS).isdisjoint(REGRESSION_AND_RECONSTRUCTION_ALGORITHMS))
        self.assertIn("dual_head_split_latent_v2_adaptive_weight", REGRESSION_AND_RECONSTRUCTION_ALGORITHMS)

    def test_resolve_improved_simulated_scenario(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            registry = DatasetRegistry(Path(tmp_dir_name) / "registry.json")
            for dataset_name, source in [
                ("real_main", "real"),
                ("simulated_v2", "simulated"),
                ("improved_simulated_residual_vae_v2", "improved_simulated"),
            ]:
                registry.register(
                    DatasetSpec(
                        name=dataset_name,
                        bundle_dir=Path(tmp_dir_name) / dataset_name,
                        source=source,
                    )
                )

            resolved = resolve_scenario("improved_simulated_pretrain_real_finetune", registry=registry)
            self.assertEqual(resolved.pretraining_dataset.name, "improved_simulated_residual_vae_v2")
            self.assertEqual(resolved.pretraining_dataset.source, "improved_simulated")
            self.assertEqual(resolved.finetuning_dataset.name, "real_main")
            self.assertEqual(resolved.validation_dataset.name, "real_main")
            self.assertEqual(resolved.test_dataset.name, "real_main")

    def test_resolve_improved_simulated_mixed_training_scenario(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            registry = DatasetRegistry(Path(tmp_dir_name) / "registry.json")
            for dataset_name, source in [
                ("real_main", "real"),
                ("simulated_v2", "simulated"),
                ("improved_simulated_residual_vae_v2", "improved_simulated"),
            ]:
                registry.register(
                    DatasetSpec(
                        name=dataset_name,
                        bundle_dir=Path(tmp_dir_name) / dataset_name,
                        source=source,
                    )
                )

            resolved = resolve_scenario("improved_simulated_mixed_real_train", registry=registry)
            self.assertIsNone(resolved.pretraining_dataset)
            self.assertEqual(resolved.mixed_training_dataset.name, "improved_simulated_residual_vae_v2")
            self.assertEqual(resolved.finetuning_dataset.name, "real_main")
            self.assertEqual(resolved.validation_dataset.name, "real_main")
            self.assertEqual(resolved.test_dataset.name, "real_main")

    def test_resolve_combined_improved_simulated_pretraining_scenario(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            registry = DatasetRegistry(Path(tmp_dir_name) / "registry.json")
            for dataset_name, source in [
                ("real_main", "real"),
                ("simulated_v2", "simulated"),
                ("improved_simulated_residual_vae_v2", "improved_simulated"),
                ("improved_simulated_v2_plus_v3", "improved_simulated"),
            ]:
                registry.register(
                    DatasetSpec(
                        name=dataset_name,
                        bundle_dir=Path(tmp_dir_name) / dataset_name,
                        source=source,
                    )
                )

            resolved = resolve_scenario("improved_simulated_v2_plus_v3_pretrain_real_finetune", registry=registry)
            self.assertEqual(resolved.pretraining_dataset.name, "improved_simulated_v2_plus_v3")
            self.assertEqual(resolved.pretraining_dataset.source, "improved_simulated")
            self.assertIsNone(resolved.mixed_training_dataset)

    def test_resolve_combined_improved_simulated_mixed_training_scenario(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            registry = DatasetRegistry(Path(tmp_dir_name) / "registry.json")
            for dataset_name, source in [
                ("real_main", "real"),
                ("simulated_v2", "simulated"),
                ("improved_simulated_residual_vae_v2", "improved_simulated"),
                ("improved_simulated_v2_plus_v3", "improved_simulated"),
            ]:
                registry.register(
                    DatasetSpec(
                        name=dataset_name,
                        bundle_dir=Path(tmp_dir_name) / dataset_name,
                        source=source,
                    )
                )

            resolved = resolve_scenario("improved_simulated_v2_plus_v3_mixed_real_train", registry=registry)
            self.assertIsNone(resolved.pretraining_dataset)
            self.assertEqual(resolved.mixed_training_dataset.name, "improved_simulated_v2_plus_v3")


if __name__ == "__main__":
    unittest.main()
