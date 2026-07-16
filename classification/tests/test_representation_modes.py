from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import optuna
import torch

from classification.data import build_representation_from_signal
from classification.models import build_classifier
from classification.optuna_study import default_backbone, suggest_backbone


class RepresentationModeTests(unittest.TestCase):
    def test_gadf_only_repeated_repeats_the_same_channel(self) -> None:
        signal = np.linspace(0.0, 1.0, 32, dtype=np.float32)
        payload = build_representation_from_signal(
            signal,
            representation_mode="gadf_only_repeated",
            image_size=16,
        )
        self.assertEqual(payload.shape, (3, 16, 16))
        self.assertTrue(np.allclose(payload[0], payload[1]))
        self.assertTrue(np.allclose(payload[1], payload[2]))

    def test_raw_signal_1d_returns_single_channel_sequence(self) -> None:
        signal = np.linspace(0.0, 1.0, 32, dtype=np.float32)
        payload = build_representation_from_signal(
            signal,
            representation_mode="raw_signal_1d",
            image_size=16,
        )
        self.assertEqual(payload.shape, (1, 32))

    def test_spectrum_cnn_1d_classifier_accepts_sequence_input(self) -> None:
        model = build_classifier(
            backbone="spectrum_cnn_1d",
            in_channels=1,
            input_ndim=3,
            num_classes=2,
            base_channels=8,
        )
        logits = model(torch.randn(4, 1, 128))
        self.assertEqual(tuple(logits.shape), (4, 2))

    def test_mixed_optuna_backbone_uses_custom_when_torchvision_unavailable(self) -> None:
        trial = optuna.trial.FixedTrial({})
        with mock.patch("classification.optuna_study.is_torchvision_resnet18_available", return_value=False):
            self.assertEqual(suggest_backbone(trial, "mixed"), "custom_resnet18_like")
            self.assertEqual(default_backbone("mixed"), "custom_resnet18_like")


if __name__ == "__main__":
    unittest.main()
