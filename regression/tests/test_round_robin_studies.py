from __future__ import annotations

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from regression.data.dataset_registry import DatasetRegistry
from regression.data.dataset_specs import DatasetSpec
from regression.data_pipeline.exports.writer import ExportBundle
from regression.utils.paths import REGRESSION_V2_CHECKPOINTS_DIR
from regression.optuna.round_robin_studies import (
    DIRECT_METRICS,
    RECONSTRUCTION_METRICS,
    _build_feature_matrix,
    _bundle_peak_regions,
    _may_early_stop_epoch,
    _may_prune_epoch,
    _validate_channel_window,
    StudySpec,
    build_study_specs,
    prepare_scenario_data,
    resolve_studies_root,
    resolve_version_metadata,
    slugify_version,
)
from regression.data_pipeline.exports.writer import write_export_bundle


def _record(sample_id: str, source: str, shift: float) -> dict[str, object]:
    counts = np.linspace(0.0, 1.0, 16, dtype=np.float64) + shift
    return {
        "sample_id": sample_id,
        "pair_id": None,
        "source": source,
        "stage": None,
        "counts": counts,
        "counts_log1p": np.log1p(counts),
        "peak_features": np.full(4, shift, dtype=np.float64),
        "peak_regions": np.zeros(16, dtype=np.float32),
        "composition": np.array([shift, 100.0 - shift], dtype=np.float64),
        "composition_sigma": np.array([0.1, 0.2], dtype=np.float64),
        "metadata": {"live_time": 1.0, "flux": 1.0},
    }


class RoundRobinStudySpecTests(unittest.TestCase):
    def test_version_helpers_match_complete_pipeline_slugging_rules(self) -> None:
        self.assertEqual(slugify_version("2"), "2")
        self.assertEqual(resolve_version_metadata("2"), ("2", "2"))
        self.assertEqual(
            resolve_studies_root(None, version_slug="2"),
            REGRESSION_V2_CHECKPOINTS_DIR / "studies_2",
        )
        self.assertEqual(
            resolve_studies_root(Path("/tmp/custom"), version_slug="2"),
            Path("/tmp/custom"),
        )
        with self.assertRaises(ValueError):
            resolve_version_metadata("   ")
        with self.assertRaises(ValueError):
            resolve_version_metadata("version 2")

    def test_channel_window_slices_counts_and_leaves_peak_features_intact(self) -> None:
        bundle = ExportBundle(
            bundle_dir=Path("/tmp/mock_bundle"),
            manifest={},
            metadata_rows=[
                {"sample_id": "a", "source": "real", "stage": 0, "metadata": {}},
                {"sample_id": "b", "source": "real", "stage": 0, "metadata": {}},
            ],
            arrays={
                "counts_log1p": np.arange(20, dtype=np.float32).reshape(2, 10),
                "peak_features": np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                "peak_regions": np.arange(20, dtype=np.float32).reshape(2, 10) / 10.0,
                "composition": np.asarray([[0.1, 0.9], [0.2, 0.8]], dtype=np.float32),
            },
        )
        indices = np.asarray([0, 1], dtype=np.int64)

        counts_only = _build_feature_matrix(
            bundle,
            indices,
            feature_mode="counts_only",
            channel_start=2,
            channel_stop=5,
        )
        fused = _build_feature_matrix(
            bundle,
            indices,
            feature_mode="counts_peak_fused",
            channel_start=2,
            channel_stop=5,
        )
        peaks_only = _build_feature_matrix(
            bundle,
            indices,
            feature_mode="peak_only",
            channel_start=2,
            channel_stop=5,
        )

        self.assertEqual(counts_only.shape, (2, 4))
        np.testing.assert_array_equal(counts_only[0], np.asarray([2.0, 3.0, 4.0, 5.0], dtype=np.float32))
        self.assertEqual(fused.shape, (2, 6))
        np.testing.assert_array_equal(fused[:, :4], counts_only)
        np.testing.assert_array_equal(fused[:, 4:], bundle.arrays["peak_features"])
        np.testing.assert_array_equal(peaks_only, bundle.arrays["peak_features"])

    def test_peak_region_fallback_and_channel_validation(self) -> None:
        bundle = ExportBundle(
            bundle_dir=Path("/tmp/mock_bundle"),
            manifest={},
            metadata_rows=[{"sample_id": "a", "source": "real", "stage": 0, "metadata": {}}],
            arrays={
                "counts_log1p": np.arange(10, dtype=np.float32).reshape(1, 10),
                "peak_features": np.zeros((1, 0), dtype=np.float32),
                "peak_regions": np.zeros((1, 0), dtype=np.float32),
                "composition": np.asarray([[0.1, 0.9]], dtype=np.float32),
            },
        )

        self.assertEqual(_validate_channel_window(available_channels=10, channel_start=2, channel_stop=5), (2, 5))
        zeros = _bundle_peak_regions(bundle, np.asarray([0], dtype=np.int64), channel_start=2, channel_stop=5)
        self.assertEqual(zeros.shape, (1, 4))
        np.testing.assert_array_equal(zeros, np.zeros((1, 4), dtype=np.float32))

        with self.assertRaises(ValueError):
            _validate_channel_window(available_channels=10, channel_start=5, channel_stop=4)
        with self.assertRaises(ValueError):
            _validate_channel_window(available_channels=10, channel_start=0, channel_stop=10)

    def test_prune_and_early_stop_gates_wait_for_minimum_finetune_epochs(self) -> None:
        self.assertFalse(_may_prune_epoch(48, min_finetune_epochs_before_prune=50))
        self.assertTrue(_may_prune_epoch(49, min_finetune_epochs_before_prune=50))
        self.assertFalse(_may_early_stop_epoch(48, min_finetune_epochs_before_early_stop=50))
        self.assertTrue(_may_early_stop_epoch(49, min_finetune_epochs_before_early_stop=50))

    def test_build_study_specs_expands_algorithm_groups_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            registry = DatasetRegistry(tmp_dir / "registry.json")
            for dataset_name, source in [
                ("real_main", "real"),
                ("simulated_v2", "simulated"),
                ("improved_simulated_residual_vae_v2", "improved_simulated"),
            ]:
                registry.register(
                    DatasetSpec(
                        name=dataset_name,
                        bundle_dir=tmp_dir / dataset_name,
                        source=source,
                    )
                )

            args = Namespace(
                studies_root=tmp_dir / "studies",
                scenarios=["real_only"],
                algorithms=["ridge", "mlp_ae"],
                reconstruction_metrics=list(RECONSTRUCTION_METRICS),
                feature_mode="counts_only",
            )

            specs = build_study_specs(args, registry)

            self.assertEqual(len(specs), len(DIRECT_METRICS) + len(RECONSTRUCTION_METRICS))

            direct_spec = next(spec for spec in specs if spec.algorithm == "ridge")
            self.assertEqual(direct_spec.metric_name, "composition_mse")
            self.assertEqual(direct_spec.regression_type, "regression_only")
            self.assertIn("regression_only", str(direct_spec.study_dir))
            self.assertEqual(direct_spec.study_name, "real_only__regression_only__ridge__composition_mse")

            recon_specs = [spec for spec in specs if spec.algorithm == "mlp_ae"]
            self.assertEqual({spec.metric_name for spec in recon_specs}, set(RECONSTRUCTION_METRICS))
            self.assertTrue(all(spec.regression_type == "regression_plus_reconstruction" for spec in recon_specs))
            self.assertTrue(all("regression_plus_reconstruction" in str(spec.study_dir) for spec in recon_specs))

    def test_new_dual_head_architecture_gets_reconstruction_metric_studies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            registry = DatasetRegistry(tmp_dir / "registry.json")
            for dataset_name, source in [
                ("real_main", "real"),
                ("simulated_v2", "simulated"),
                ("improved_simulated_residual_vae_v2", "improved_simulated"),
            ]:
                registry.register(
                    DatasetSpec(
                        name=dataset_name,
                        bundle_dir=tmp_dir / dataset_name,
                        source=source,
                    )
                )

            args = Namespace(
                studies_root=tmp_dir / "studies",
                scenarios=["real_only"],
                algorithms=["dual_head_constrained_additive"],
                reconstruction_metrics=list(RECONSTRUCTION_METRICS),
                feature_mode="counts_only",
            )

            specs = build_study_specs(args, registry)

            self.assertEqual(len(specs), len(RECONSTRUCTION_METRICS))
            self.assertEqual({spec.metric_name for spec in specs}, set(RECONSTRUCTION_METRICS))
            self.assertTrue(all(spec.algorithm == "dual_head_constrained_additive" for spec in specs))
            self.assertTrue(all(spec.regression_type == "regression_plus_reconstruction" for spec in specs))

    def test_dual_head_mlp_free_vae_gets_reconstruction_metric_studies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            registry = DatasetRegistry(tmp_dir / "registry.json")
            for dataset_name, source in [
                ("real_main", "real"),
                ("simulated_v2", "simulated"),
                ("improved_simulated_residual_vae_v2", "improved_simulated"),
            ]:
                registry.register(
                    DatasetSpec(
                        name=dataset_name,
                        bundle_dir=tmp_dir / dataset_name,
                        source=source,
                    )
                )

            args = Namespace(
                studies_root=tmp_dir / "studies",
                scenarios=["real_only"],
                algorithms=["dual_head_mlp_free_vae"],
                reconstruction_metrics=list(RECONSTRUCTION_METRICS),
                feature_mode="counts_only",
            )

            specs = build_study_specs(args, registry)

            self.assertEqual(len(specs), len(RECONSTRUCTION_METRICS))
            self.assertEqual({spec.metric_name for spec in specs}, set(RECONSTRUCTION_METRICS))
            self.assertTrue(all(spec.algorithm == "dual_head_mlp_free_vae" for spec in specs))
            self.assertTrue(all(spec.regression_type == "regression_plus_reconstruction" for spec in specs))

    def test_dual_head_split_latent_v2_peak_routing_gets_reconstruction_metric_studies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            registry = DatasetRegistry(tmp_dir / "registry.json")
            for dataset_name, source in [
                ("real_main", "real"),
                ("simulated_v2", "simulated"),
                ("improved_simulated_residual_vae_v2", "improved_simulated"),
            ]:
                registry.register(
                    DatasetSpec(
                        name=dataset_name,
                        bundle_dir=tmp_dir / dataset_name,
                        source=source,
                    )
                )

            args = Namespace(
                studies_root=tmp_dir / "studies",
                scenarios=["real_only"],
                algorithms=["dual_head_split_latent_v2_peak_routing"],
                reconstruction_metrics=list(RECONSTRUCTION_METRICS),
                feature_mode="counts_only",
            )

            specs = build_study_specs(args, registry)

            self.assertEqual(len(specs), len(RECONSTRUCTION_METRICS))
            self.assertEqual({spec.metric_name for spec in specs}, set(RECONSTRUCTION_METRICS))
            self.assertTrue(all(spec.algorithm == "dual_head_split_latent_v2_peak_routing" for spec in specs))
            self.assertTrue(all(spec.regression_type == "regression_plus_reconstruction" for spec in specs))

    def test_prepare_scenario_data_mixes_improved_simulated_only_into_train_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            registry = DatasetRegistry(tmp_dir / "registry.json")

            real_dir = tmp_dir / "real_main"
            improved_dir = tmp_dir / "improved_simulated_v2"
            simulated_dir = tmp_dir / "simulated_v2"
            write_export_bundle(
                real_dir,
                [_record(f"real::{idx}", "real", 0.1 + idx * 0.01) for idx in range(10)],
                dataset_name="real_main",
            )
            write_export_bundle(
                improved_dir,
                [_record(f"improved::{idx}", "improved_simulated", 1.0 + idx * 0.01) for idx in range(4)],
                dataset_name="improved_simulated_residual_vae_v2",
            )
            write_export_bundle(
                simulated_dir,
                [_record(f"sim::{idx}", "simulated", 2.0 + idx * 0.01) for idx in range(6)],
                dataset_name="simulated_v2",
            )
            registry.register(DatasetSpec(name="real_main", bundle_dir=real_dir, source="real"))
            registry.register(
                DatasetSpec(
                    name="improved_simulated_residual_vae_v2",
                    bundle_dir=improved_dir,
                    source="improved_simulated",
                )
            )
            registry.register(DatasetSpec(name="simulated_v2", bundle_dir=simulated_dir, source="simulated"))

            spec = StudySpec(
                scenario_name="improved_simulated_mixed_real_train",
                algorithm="ridge",
                regression_type="regression_only",
                metric_name="composition_mse",
                feature_mode="counts_only",
                study_dir=tmp_dir / "studies" / "dummy",
            )
            data = prepare_scenario_data(
                spec,
                registry,
                test_fraction=0.2,
                validation_fraction=0.2,
                seed=42,
                smoke=False,
                smoke_max_real=64,
                smoke_max_pretrain=128,
                channel_start=0,
                channel_stop=15,
            )

            self.assertIsNone(data.pretrain_inputs)
            self.assertEqual(data.val_inputs.shape[0], 2)
            self.assertEqual(data.test_inputs.shape[0], 2)
            self.assertEqual(data.train_inputs.shape[0], 6 + 4)


if __name__ == "__main__":
    unittest.main()
