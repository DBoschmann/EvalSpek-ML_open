"""Regression_v2 model factories."""

from regression.models.classical import build_classical_estimator
from regression.models.neural import (
    CNNRegressor,
    MLPRegressor,
    TransformerRegressor,
    build_neural_regressor,
)
from regression.models.reconstructive import (
    CNNAERegressor,
    CNNVAERegressor,
    DualHeadConstrainedAdditiveRegressor,
    DualHeadMLPFreeAdditiveRegressor,
    DualHeadSplitLatentRegressor,
    MLPAERegressor,
    MLPVAERegressor,
    TransformerAERegressor,
    TransformerVAERegressor,
    build_reconstructive_model,
)

__all__ = [
    "build_classical_estimator",
    "CNNRegressor",
    "MLPRegressor",
    "TransformerRegressor",
    "build_neural_regressor",
    "CNNAERegressor",
    "CNNVAERegressor",
    "DualHeadConstrainedAdditiveRegressor",
    "DualHeadMLPFreeAdditiveRegressor",
    "DualHeadSplitLatentRegressor",
    "MLPAERegressor",
    "MLPVAERegressor",
    "TransformerAERegressor",
    "TransformerVAERegressor",
    "build_reconstructive_model",
]
