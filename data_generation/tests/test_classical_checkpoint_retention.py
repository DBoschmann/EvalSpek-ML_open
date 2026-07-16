from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from data_generation.data import PairBundle
from data_generation import training


class _FakeFeaturePipeline:
    def to_summary(self) -> dict[str, object]:
        return {"kind": "fake"}


class _FakeEstimator:
    def predict(self, inputs: np.ndarray) -> np.ndarray:
        return np.zeros_like(inputs, dtype=np.float32)


def _fake_prediction_bundle(
    pair_bundle: PairBundle,
    indices: np.ndarray,
    *,
    alpha_shrinkage: float,
) -> training.PredictionBundle:
    width = pair_bundle.channel_stop - pair_bundle.channel_start + 1
    channel_metrics = {
        "uncorrected_mean_abs_error": np.zeros(width, dtype=np.float32),
        "corrected_mean_abs_error": np.zeros(width, dtype=np.float32),
        "mean_abs_error_improvement": np.zeros(width, dtype=np.float32),
        "uncorrected_mean_signed_error": np.zeros(width, dtype=np.float32),
        "corrected_mean_signed_error": np.zeros(width, dtype=np.float32),
    }
    metrics = {
        "corrected_mse": 0.0,
        "corrected_linf": 0.0,
        "uncorrected_mse": 1.0,
        "uncorrected_linf": 1.0,
    }
    return training.PredictionBundle(
        pair_ids=[pair_bundle.pair_ids[int(index)] for index in indices.tolist()],
        channel_start=pair_bundle.channel_start,
        channel_stop=pair_bundle.channel_stop,
        simulated_counts_log1p=pair_bundle.simulated_counts_log1p[indices],
        real_counts_log1p=pair_bundle.real_counts_log1p[indices],
        delta_true=pair_bundle.delta[indices],
        delta_pred=np.zeros((len(indices), width), dtype=np.float32),
        corrected_counts_log1p=pair_bundle.simulated_counts_log1p[indices],
        alpha_shrinkage=alpha_shrinkage,
        metrics=metrics,
        sample_metrics=[],
        channel_metrics=channel_metrics,
    )


class ClassicalCheckpointRetentionTests(unittest.TestCase):
    def test_classical_training_honors_save_checkpoints_false(self) -> None:
        original_fit_feature_pipeline = training.fit_feature_pipeline
        original_fit_classical_estimator = training.fit_classical_estimator
        original_predict_for_indices = training.predict_for_indices
        try:
            training.fit_feature_pipeline = lambda *args, **kwargs: (  # type: ignore[assignment]
                _FakeFeaturePipeline(),
                np.zeros((2, 3), dtype=np.float32),
                np.zeros((2, 3), dtype=np.float32),
            )
            training.fit_classical_estimator = lambda *args, **kwargs: _FakeEstimator()  # type: ignore[assignment]
            training.predict_for_indices = (  # type: ignore[assignment]
                lambda model, pair_bundle, indices, **kwargs: _fake_prediction_bundle(
                    pair_bundle,
                    indices,
                    alpha_shrinkage=float(kwargs["alpha_shrinkage"]),
                )
            )
            pair_bundle = PairBundle(
                pair_ids=["a", "b", "c"],
                real_names=["ra", "rb", "rc"],
                simulated_names=["sa", "sb", "sc"],
                channel_start=0,
                channel_stop=2,
                simulated_counts_log1p=np.zeros((3, 3), dtype=np.float32),
                real_counts_log1p=np.zeros((3, 3), dtype=np.float32),
                delta=np.zeros((3, 3), dtype=np.float32),
                composition=np.zeros((3, 2), dtype=np.float32),
                composition_sigma=None,
                metadata_features=np.zeros((3, 3), dtype=np.float32),
                peak_regions=None,
                metadata_rows=[{"pair_id": "a"}, {"pair_id": "b"}, {"pair_id": "c"}],
            )
            config = training.TrainingConfig(
                model_type="pls_delta",
                save_checkpoints=False,
                channel_start=0,
                channel_stop=2,
                counts_length=3,
            )
            with tempfile.TemporaryDirectory() as tmp:
                artifacts = training._train_classical_delta_model(
                    config,
                    run_dir=Path(tmp),
                    pair_bundle=pair_bundle,
                    train_indices=np.asarray([0], dtype=np.int64),
                    val_indices=np.asarray([1], dtype=np.int64),
                    test_indices=np.asarray([2], dtype=np.int64),
                    input_scaling_stats={"mode": "log1p"},
                )
                self.assertIsNone(artifacts.checkpoint_path)
                self.assertFalse((Path(tmp) / "best_model.pt").exists())
                metrics = training.json.loads((Path(tmp) / "metrics.json").read_text(encoding="utf-8"))
                self.assertIsNone(metrics["checkpoint_path"])
        finally:
            training.fit_feature_pipeline = original_fit_feature_pipeline  # type: ignore[assignment]
            training.fit_classical_estimator = original_fit_classical_estimator  # type: ignore[assignment]
            training.predict_for_indices = original_predict_for_indices  # type: ignore[assignment]
            torch.set_default_dtype(torch.float32)


if __name__ == "__main__":
    unittest.main()
