from __future__ import annotations

import numpy as np
import pytest

from regression.features.preprocessing import apply_standardization, fit_standardization


def test_standardization_uses_training_statistics_and_handles_constant_channels() -> None:
    train = np.asarray([[1.0, 5.0], [3.0, 5.0]], dtype=np.float32)
    validation = np.asarray([[5.0, 5.0]], dtype=np.float32)

    stats = fit_standardization(train)
    transformed = apply_standardization(validation, stats)

    np.testing.assert_allclose(stats.mean, [[2.0, 5.0]])
    np.testing.assert_allclose(stats.std, [[1.0, 1.0]])
    np.testing.assert_allclose(transformed, [[3.0, 0.0]])


def test_standardization_rejects_feature_dimension_mismatch() -> None:
    stats = fit_standardization(np.ones((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="Feature dimensions"):
        apply_standardization(np.ones((2, 2), dtype=np.float32), stats)
