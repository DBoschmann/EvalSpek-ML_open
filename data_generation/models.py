from data_generation.features import available_classical_model_types
from data_generation.correction.architectures import (
    ConditionalDiffusionResidual1D,
    GatedResidualAutoencoder,
    ResidualAutoencoder,
    ResidualCNN1D,
    ResidualMLP,
    ResidualVAE,
    ShallowResidualUNet1D,
    SplitBackgroundPeakCorrector,
    available_model_types as _available_neural_model_types,
    build_model,
)


def available_model_types() -> tuple[str, ...]:
    neural = _available_neural_model_types()
    return neural + tuple(model_type for model_type in available_classical_model_types() if model_type not in neural)


__all__ = [
    "ConditionalDiffusionResidual1D",
    "GatedResidualAutoencoder",
    "ResidualAutoencoder",
    "ResidualCNN1D",
    "ResidualMLP",
    "ResidualVAE",
    "ShallowResidualUNet1D",
    "SplitBackgroundPeakCorrector",
    "available_model_types",
    "build_model",
]
