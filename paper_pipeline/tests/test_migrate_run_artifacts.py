from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from paper_pipeline.migrate_run_artifacts import migrate_run_artifacts


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _candidate_payload(run_dir: Path, *, selected: bool) -> dict[str, object]:
    name = "candidate_01__gbm_pca_delta__trial_0002" if selected else "candidate_02__svr_pca_delta__trial_0003"
    candidate_dir = run_dir / "iteration_01" / name
    checkpoint = _write(candidate_dir / "delta_retrain" / "best_model.pt")
    improved_root = _write(candidate_dir / "corrected_root" / "improved_root.dill")
    improved_pair = _write(candidate_dir / "corrected_root" / "improved_pair.dill")
    next_pair = _write(candidate_dir / "improved_pairs.dill")
    _write(candidate_dir / "classification_data.dill")
    _write(candidate_dir / "current_pair_simulated.dill")
    _write_json(
        candidate_dir / "delta_retrain" / "metrics.json",
        {
            "validation_prediction_summary": {"sample_metrics": [{"pair_id": "a"}], "metrics": {"mse": 1.0}},
            "test_prediction_summary": {"sample_metrics": [{"pair_id": "b"}], "metrics": {"mse": 2.0}},
        },
    )
    _write(candidate_dir / "delta_retrain" / "validation_predictions.json")
    _write(candidate_dir / "delta_retrain" / "figures" / "plot.png")
    return {
        "model_type": "gbm_pca_delta" if selected else "svr_pca_delta",
        "delta_trial_number": 2 if selected else 3,
        "checkpoint_path": str(checkpoint),
        "improved_root_dill": str(improved_root),
        "improved_pair_simulated_dill": str(improved_pair),
        "next_pair_dill": str(next_pair),
        "classification_study_dir": str(candidate_dir / "classification_studies"),
        "classification_best_validation_accuracy": 0.6,
        "classification_best_test_accuracy": 0.7,
    }


class MigrateRunArtifactsTests(unittest.TestCase):
    def test_apply_minimal_migration_preserves_selected_and_removes_transients(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            selected = _candidate_payload(run_dir, selected=True)
            discarded = _candidate_payload(run_dir, selected=False)
            partial_dir = run_dir / "iteration_02" / "candidate_01__partial__trial_0000"
            _write(partial_dir / "classification_data.dill")
            trial_dir = run_dir / "iteration_01" / "delta_studies" / "study" / "trials" / "trial_0000"
            _write(trial_dir / "best_model.pt")
            _write(trial_dir / "test_channel_errors.json")
            _write_json(
                run_dir / "pipeline_manifest.json",
                {
                    "iterations": [
                        {
                            "iteration": 1,
                            "candidates": [selected, discarded],
                            "selected_candidate_model_type": "gbm_pca_delta",
                            "selected_candidate_trial_number": 2,
                        }
                    ]
                },
            )

            summary = migrate_run_artifacts(run_dir, apply=True)

            self.assertEqual("minimal", summary["artifact_retention"])
            self.assertTrue(Path(str(selected["checkpoint_path"])).exists())
            self.assertTrue(Path(str(selected["improved_root_dill"])).exists())
            self.assertTrue(Path(str(selected["next_pair_dill"])).exists())
            self.assertFalse(Path(str(selected["improved_pair_simulated_dill"])).exists())
            self.assertFalse((Path(str(selected["checkpoint_path"])).parent / "validation_predictions.json").exists())
            self.assertFalse((Path(str(selected["checkpoint_path"])).parent / "figures").exists())
            self.assertFalse(Path(str(discarded["checkpoint_path"])).exists())
            self.assertFalse(Path(str(discarded["improved_root_dill"])).exists())
            self.assertFalse(Path(str(discarded["next_pair_dill"])).exists())
            self.assertFalse(partial_dir.exists())
            self.assertFalse((trial_dir / "best_model.pt").exists())
            self.assertFalse((trial_dir / "test_channel_errors.json").exists())

            metrics = json.loads((Path(str(selected["checkpoint_path"])).parent / "metrics.json").read_text(encoding="utf-8"))
            self.assertNotIn("sample_metrics", metrics["validation_prediction_summary"])
            manifest = json.loads((run_dir / "pipeline_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual("minimal", manifest["artifact_retention"])
            self.assertEqual(1, len(manifest["artifact_migrations"]))


if __name__ == "__main__":
    unittest.main()
