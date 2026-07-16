from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest

from paper_pipeline import run_paper_pipeline as pipeline


def _resume_args() -> Namespace:
    return Namespace(
        pipeline_name="sweep",
        pipeline_root=Path("data/full_pipeline_runs"),
        real_dill=Path("data/dills/spectra_list.dill"),
        pair_dill=Path("data/dills/real_sim_pairs.dill"),
        simulated_root_dill=Path("data/dills/data_sim_root.dill"),
        simulated_v2_dill=Path("data/dills/data_sim_v2.dill"),
        channel_start=100,
        channel_stop=12800,
        classification_decision_split="validation",
        classification_threshold=0.55,
        delta_trials_per_algorithm=5,
        classification_trials=10,
        regression_trials=25,
        max_iterations=20,
        seed=42,
        skip_regression=False,
        artifact_retention="minimal",
    )


def _candidate_payload() -> dict[str, object]:
    return {
        "model_type": "gbm_pca_delta",
        "delta_trial_number": 2,
        "delta_objective_value": 0.1,
        "checkpoint_path": "run/iteration_01/candidate/best_model.pt",
        "improved_root_dill": "run/iteration_01/candidate/improved_root.dill",
        "improved_pair_simulated_dill": "run/iteration_01/candidate/improved_pair_simulated.dill",
        "next_pair_dill": "run/iteration_01/candidate/improved_pairs.dill",
        "classification_study_dir": "run/iteration_01/candidate/classification",
        "classification_best_trial": 1,
        "classification_best_validation_accuracy": 0.6,
        "classification_best_test_accuracy": 0.7,
    }


def _write_marker(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")
    return path


def _candidate_evaluation(candidate_dir: Path, model_type: str, trial_number: int) -> pipeline.CandidateEvaluation:
    delta_candidate = pipeline.DeltaTrialCandidate(
        model_type=model_type,
        study_dir=candidate_dir / "study",
        trial_number=trial_number,
        objective_value=0.1,
        trial_config_path=candidate_dir / "study" / "trial_config.json",
        trial_summary_path=candidate_dir / "study" / "trial_summary.json",
    )
    return pipeline.CandidateEvaluation(
        candidate_dir=candidate_dir,
        delta_candidate=delta_candidate,
        checkpoint_path=_write_marker(candidate_dir / "delta_retrain" / "best_model.pt"),
        improved_root_dill=_write_marker(candidate_dir / "corrected_root" / "improved_root.dill"),
        improved_pair_simulated_dill=_write_marker(candidate_dir / "corrected_root" / "improved_pair_simulated.dill"),
        next_pair_dill=_write_marker(candidate_dir / "improved_pairs.dill"),
        classification_data_dill=_write_marker(candidate_dir / "classification_data.dill"),
        classification_study_dir=candidate_dir / "classification_studies",
        classification_best_trial=1,
        classification_best_validation_accuracy=0.6,
        classification_best_test_accuracy=0.7,
    )


class PipelineResumeTests(unittest.TestCase):
    def test_validate_resume_manifest_accepts_matching_manifest(self) -> None:
        args = _resume_args()
        data_loader_summary = {"pair_samples": 312}
        manifest = {
            "pipeline_name": "sweep",
            "channel_start": 100,
            "channel_stop": 12800,
            "channel_count": 12701,
            "classification_decision_split": "validation",
            "classification_threshold": 0.55,
            "artifact_retention": "minimal",
            "paths": {
                "real_dill": "data/dills/spectra_list.dill",
                "pair_dill": "data/dills/real_sim_pairs.dill",
                "simulated_root_dill": "data/dills/data_sim_root.dill",
                "simulated_v2_dill": "data/dills/data_sim_v2.dill",
                "pipeline_root": "data/full_pipeline_runs/sweep",
            },
            "data_loader_summary": data_loader_summary,
            "iterations": [
                {
                    "iteration": 1,
                    "candidates": [_candidate_payload()],
                    "selected_candidate_model_type": "gbm_pca_delta",
                    "selected_candidate_trial_number": 2,
                }
            ],
        }

        iterations = pipeline.validate_resume_manifest(
            manifest,
            args=args,
            data_loader_summary=data_loader_summary,
        )

        self.assertEqual(1, len(iterations))
        selected = pipeline.selected_candidate_payload_from_iteration(iterations[0])
        self.assertEqual("run/iteration_01/candidate/improved_pairs.dill", selected["next_pair_dill"])

    def test_validate_resume_manifest_rejects_changed_decision_split(self) -> None:
        args = _resume_args()
        args.classification_decision_split = "test"
        manifest = {
            "pipeline_name": "sweep",
            "channel_start": 100,
            "channel_stop": 12800,
            "channel_count": 12701,
            "classification_decision_split": "validation",
            "classification_threshold": 0.55,
            "artifact_retention": "minimal",
            "paths": {
                "real_dill": "data/dills/spectra_list.dill",
                "pair_dill": "data/dills/real_sim_pairs.dill",
                "simulated_root_dill": "data/dills/data_sim_root.dill",
                "simulated_v2_dill": "data/dills/data_sim_v2.dill",
                "pipeline_root": "data/full_pipeline_runs/sweep",
            },
            "iterations": [
                {
                    "iteration": 1,
                    "candidates": [_candidate_payload()],
                    "selected_candidate_model_type": "gbm_pca_delta",
                    "selected_candidate_trial_number": 2,
                }
            ],
        }

        with self.assertRaisesRegex(ValueError, "classification_decision_split"):
            pipeline.validate_resume_manifest(
                manifest,
                args=args,
                data_loader_summary={"pair_samples": 312},
            )

    def test_validate_resume_manifest_accepts_finished_max_iteration_extension(self) -> None:
        args = _resume_args()
        args.max_iterations = 2
        data_loader_summary = {"pair_samples": 312}
        manifest = {
            "pipeline_name": "sweep",
            "channel_start": 100,
            "channel_stop": 12800,
            "channel_count": 12701,
            "classification_decision_split": "validation",
            "classification_threshold": 0.55,
            "max_iterations": 1,
            "artifact_retention": "minimal",
            "finished_at_utc": "2026-06-17T10:00:00+00:00",
            "stop_reason": "max_iterations_reached",
            "stop_iteration": 1,
            "paths": {
                "real_dill": "data/dills/spectra_list.dill",
                "pair_dill": "data/dills/real_sim_pairs.dill",
                "simulated_root_dill": "data/dills/data_sim_root.dill",
                "simulated_v2_dill": "data/dills/data_sim_v2.dill",
                "pipeline_root": "data/full_pipeline_runs/sweep",
            },
            "data_loader_summary": data_loader_summary,
            "iterations": [
                {
                    "iteration": 1,
                    "candidates": [_candidate_payload()],
                    "selected_candidate_model_type": "gbm_pca_delta",
                    "selected_candidate_trial_number": 2,
                }
            ],
        }

        iterations = pipeline.validate_resume_manifest(
            manifest,
            args=args,
            data_loader_summary=data_loader_summary,
        )

        self.assertEqual(1, len(iterations))

    def test_validate_resume_manifest_rejects_finished_without_larger_max_iterations(self) -> None:
        args = _resume_args()
        args.max_iterations = 1
        manifest = {
            "pipeline_name": "sweep",
            "channel_start": 100,
            "channel_stop": 12800,
            "channel_count": 12701,
            "classification_decision_split": "validation",
            "classification_threshold": 0.55,
            "max_iterations": 1,
            "artifact_retention": "minimal",
            "finished_at_utc": "2026-06-17T10:00:00+00:00",
            "stop_reason": "max_iterations_reached",
            "stop_iteration": 1,
            "paths": {
                "real_dill": "data/dills/spectra_list.dill",
                "pair_dill": "data/dills/real_sim_pairs.dill",
                "simulated_root_dill": "data/dills/data_sim_root.dill",
                "simulated_v2_dill": "data/dills/data_sim_v2.dill",
                "pipeline_root": "data/full_pipeline_runs/sweep",
            },
            "iterations": [
                {
                    "iteration": 1,
                    "candidates": [_candidate_payload()],
                    "selected_candidate_model_type": "gbm_pca_delta",
                    "selected_candidate_trial_number": 2,
                }
            ],
        }

        with self.assertRaisesRegex(RuntimeError, "already finished"):
            pipeline.validate_resume_manifest(
                manifest,
                args=args,
                data_loader_summary={"pair_samples": 312},
            )

    def test_ensure_max_iteration_stop_fields_only_sets_missing_terminal_state(self) -> None:
        manifest: dict[str, object] = {}

        changed = pipeline.ensure_max_iteration_stop_fields(manifest, max_iterations=50)

        self.assertTrue(changed)
        self.assertEqual("max_iterations_reached", manifest["stop_reason"])
        self.assertEqual(50, manifest["stop_iteration"])

        changed_again = pipeline.ensure_max_iteration_stop_fields(manifest, max_iterations=60)

        self.assertFalse(changed_again)
        self.assertEqual(50, manifest["stop_iteration"])

    def test_existing_final_correction_output_reuses_matching_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "candidate" / "best_model.pt"
            simulated_v2 = root / "data_sim_v2.dill"
            output_dill = root / "final" / "trial_0001_data_sim_v2.dill"
            summary_path = root / "final" / "correction_summary.json"
            _write_marker(checkpoint)
            _write_marker(simulated_v2)
            _write_marker(output_dill)
            summary_path.write_text(
                json.dumps(
                    {
                        "checkpoint": str(checkpoint),
                        "output_name_tag": "trial_0001",
                        "outputs": [
                            {
                                "input_dill": str(simulated_v2),
                                "output_dill": str(output_dill),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            reused = pipeline.existing_final_correction_output(
                summary_path=summary_path,
                checkpoint_path=checkpoint,
                simulated_v2_dill=simulated_v2,
                output_name_tag="trial_0001",
            )

            self.assertEqual(output_dill, reused)

    def test_regression_exports_are_complete_requires_all_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = {
                "real_main": str(root / "real_main"),
                "simulated_v2": str(root / "simulated_v2"),
                "improved_simulated_v2": str(root / "improved_simulated_v2"),
                "registry_path": str(root / "registry.json"),
            }
            for key, value in payload.items():
                path = Path(value)
                if key == "registry_path":
                    _write_marker(path)
                else:
                    path.mkdir(parents=True)

            self.assertTrue(pipeline.regression_exports_are_complete(payload))
            Path(payload["registry_path"]).unlink()
            self.assertFalse(pipeline.regression_exports_are_complete(payload))

    def test_run_regression_study_uses_target_total_trials_for_resume(self) -> None:
        calls: list[list[str]] = []
        original_run_python = pipeline.run_python

        def fake_run_python(args: list[str], *, cwd: Path = pipeline.PROJECT_ROOT) -> None:
            calls.append(args)

        try:
            pipeline.run_python = fake_run_python
            pipeline.run_regression_study(
                studies_root=Path("studies"),
                n_trials=25,
                channel_start=100,
                channel_stop=12800,
            )
        finally:
            pipeline.run_python = original_run_python

        self.assertEqual(1, len(calls))
        self.assertIn("--target-total-trials", calls[0])
        target_index = calls[0].index("--target-total-trials")
        self.assertEqual("25", calls[0][target_index + 1])

    def test_resume_delta_studies_skip_completed_family_and_target_partial_study(self) -> None:
        calls: list[list[str]] = []
        original_run_python = pipeline.run_python
        original_available_model_types = pipeline.available_model_types

        def fake_run_python(args: list[str], *, cwd: Path = pipeline.PROJECT_ROOT) -> None:
            calls.append(args)

        try:
            pipeline.run_python = fake_run_python
            pipeline.available_model_types = lambda: ["residual_mlp", "residual_vae"]  # type: ignore[assignment]
            with tempfile.TemporaryDirectory() as tmp:
                iteration_dir = Path(tmp) / "iteration_03"
                completed = iteration_dir / "delta_studies" / "iter_iteration_03__residual_mlp"
                completed.mkdir(parents=True)
                (completed / "trials_summary.json").write_text('{"trials": []}', encoding="utf-8")

                pipeline.run_delta_studies_for_iteration(
                    pair_dill=Path("pairs.dill"),
                    iteration_dir=iteration_dir,
                    n_trials=5,
                    channel_start=100,
                    channel_stop=12800,
                    seed=44,
                    resume_existing=True,
                    skip_visualizations=True,
                )
        finally:
            pipeline.run_python = original_run_python
            pipeline.available_model_types = original_available_model_types  # type: ignore[assignment]

        self.assertEqual(1, len(calls))
        self.assertIn("residual_vae", calls[0])
        self.assertIn("--target-total-trials", calls[0])
        self.assertIn("--skip-visualizations", calls[0])

    def test_cleanup_minimal_artifacts_keeps_selected_reproducibility_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selected = _candidate_evaluation(root / "selected", "gbm_pca_delta", 2)
            discarded = _candidate_evaluation(root / "discarded", "residual_mlp", 3)
            evaluations = [selected, discarded]

            records = pipeline.cleanup_iteration_artifacts(
                evaluations,
                selected=selected,
                retention_policy="minimal",
            )

            self.assertTrue(selected.checkpoint_path.exists())
            self.assertTrue(selected.improved_root_dill.exists())
            self.assertTrue(selected.next_pair_dill.exists())
            self.assertFalse(selected.classification_data_dill.exists())
            self.assertFalse(selected.improved_pair_simulated_dill.exists())
            self.assertFalse((selected.candidate_dir / "current_pair_simulated.dill").exists())
            self.assertFalse(discarded.checkpoint_path.exists())
            self.assertFalse(discarded.improved_root_dill.exists())
            self.assertFalse(discarded.next_pair_dill.exists())
            removed_paths = {row["path"] for row in records}
            self.assertIn(str(discarded.checkpoint_path), removed_paths)

    def test_resource_preflight_rejects_unavailable_disk_requirement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "Resource preflight failed"):
                pipeline.require_resource_preflight(
                    output_paths={"tmp": Path(tmp)},
                    min_free_disk_gb=10**9,
                    min_available_ram_gb=0.0,
                )


if __name__ == "__main__":
    unittest.main()
