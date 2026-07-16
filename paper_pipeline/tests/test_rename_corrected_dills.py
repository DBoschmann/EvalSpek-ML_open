from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from paper_pipeline import rename_corrected_dills
from paper_pipeline.rename_corrected_dills import rename_corrected_dills as run_rename_corrected_dills


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


class RenameCorrectedDillsTests(unittest.TestCase):
    def test_apply_renames_old_improved_dills_and_updates_json_references(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            candidate_dir = run_dir / "iteration_02" / "candidate_01__gbm_pca_delta__trial_0007"
            old_root = _write(
                candidate_dir
                / "corrected_root"
                / "improved_improved_data_sim_root.dill"
            )
            old_pair = _write(
                candidate_dir
                / "corrected_root"
                / "improved_current_pair_simulated.dill"
            )
            checkpoint = _write(candidate_dir / "delta_retrain" / "best_model.pt")
            next_pair = _write(candidate_dir / "improved_pairs.dill")
            _write_json(
                candidate_dir / "corrected_root" / "correction_summary.json",
                {
                    "outputs": [
                        {"output_dill": str(old_root)},
                        {"output_dill": str(old_pair)},
                    ]
                },
            )
            _write_json(
                run_dir / "pipeline_manifest.json",
                {
                    "pipeline_name": "unit_run",
                    "iterations": [
                        {
                            "iteration": 2,
                            "selected_candidate_model_type": "gbm_pca_delta",
                            "selected_candidate_trial_number": 7,
                            "candidates": [
                                {
                                    "model_type": "gbm_pca_delta",
                                    "delta_trial_number": 7,
                                    "checkpoint_path": str(checkpoint),
                                    "improved_root_dill": str(old_root),
                                    "improved_pair_simulated_dill": str(old_pair),
                                    "next_pair_dill": str(next_pair),
                                }
                            ],
                        }
                    ],
                },
            )

            summary = run_rename_corrected_dills(run_dir, apply=True)

            new_root = old_root.with_name("trial_0007_data_sim_root.dill")
            new_pair = old_pair.with_name("trial_0007_current_pair_simulated.dill")
            self.assertEqual(2, summary["rename_count"])
            self.assertFalse(old_root.exists())
            self.assertFalse(old_pair.exists())
            self.assertTrue(new_root.exists())
            self.assertTrue(new_pair.exists())

            manifest = json.loads((run_dir / "pipeline_manifest.json").read_text(encoding="utf-8"))
            candidate = manifest["iterations"][0]["candidates"][0]
            self.assertEqual(str(new_root), candidate["improved_root_dill"])
            self.assertEqual(str(new_pair), candidate["improved_pair_simulated_dill"])
            self.assertEqual(1, len(manifest["corrected_dill_renames"]))

            correction_summary = json.loads(
                (candidate_dir / "corrected_root" / "correction_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(str(new_root), correction_summary["outputs"][0]["output_dill"])
            self.assertEqual(str(new_pair), correction_summary["outputs"][1]["output_dill"])

    def test_apply_renames_trial_tag_chain_dills_and_updates_json_references(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            candidate_dir = run_dir / "iteration_04" / "candidate_01__residual_cnn_1d__trial_0004"
            old_root = _write(
                candidate_dir
                / "corrected_root"
                / "trial_0004_trial_0002_trial_0001_data_sim_root.dill"
            )
            checkpoint = _write(candidate_dir / "delta_retrain" / "best_model.pt")
            next_pair = _write(candidate_dir / "improved_pairs.dill")
            _write_json(
                candidate_dir / "corrected_root" / "correction_summary.json",
                {"outputs": [{"output_dill": str(old_root)}]},
            )
            _write_json(
                run_dir / "pipeline_manifest.json",
                {
                    "pipeline_name": "unit_run",
                    "iterations": [
                        {
                            "iteration": 4,
                            "selected_candidate_model_type": "residual_cnn_1d",
                            "selected_candidate_trial_number": 4,
                            "candidates": [
                                {
                                    "model_type": "residual_cnn_1d",
                                    "delta_trial_number": 4,
                                    "checkpoint_path": str(checkpoint),
                                    "improved_root_dill": str(old_root),
                                    "next_pair_dill": str(next_pair),
                                }
                            ],
                        }
                    ],
                },
            )

            summary = run_rename_corrected_dills(run_dir, apply=True)

            new_root = old_root.with_name("trial_0004_data_sim_root.dill")
            self.assertEqual(1, summary["rename_count"])
            self.assertFalse(old_root.exists())
            self.assertTrue(new_root.exists())

            manifest = json.loads((run_dir / "pipeline_manifest.json").read_text(encoding="utf-8"))
            candidate = manifest["iterations"][0]["candidates"][0]
            self.assertEqual(str(new_root), candidate["improved_root_dill"])

            correction_summary = json.loads(
                (candidate_dir / "corrected_root" / "correction_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(str(new_root), correction_summary["outputs"][0]["output_dill"])

    def test_apply_refuses_when_matching_run_process_is_active(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            _write_json(run_dir / "pipeline_manifest.json", {"pipeline_name": "unit_run", "iterations": []})
            original_active_run_processes = rename_corrected_dills.active_run_processes
            try:
                rename_corrected_dills.active_run_processes = lambda *args, **kwargs: [  # type: ignore[assignment]
                    {"pid": "123", "command": "python paper_pipeline/run_paper_pipeline.py --pipeline-name unit_run"}
                ]
                with self.assertRaises(RuntimeError):
                    run_rename_corrected_dills(run_dir, apply=True)
            finally:
                rename_corrected_dills.active_run_processes = original_active_run_processes  # type: ignore[assignment]


if __name__ == "__main__":
    unittest.main()
