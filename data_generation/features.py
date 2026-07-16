from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Any

import numpy as np


FEATURE_SETS: tuple[str, ...] = (
    "fs0_raw_log1p",
    "fs2_sg_derivative",
    "fs3_pca_inputs",
)

TARGET_REPRESENTATIONS: tuple[str, ...] = (
    "delta",
    "delta_pca",
)

CLASSICAL_MODEL_TYPES: tuple[str, ...] = (
    "pls_delta",
    "svr_pca_delta",
    "krr_pca_delta",
    "gbm_pca_delta",
)


def available_feature_sets() -> tuple[str, ...]:
    return FEATURE_SETS


def available_target_representations() -> tuple[str, ...]:
    return TARGET_REPRESENTATIONS


def available_classical_model_types() -> tuple[str, ...]:
    return CLASSICAL_MODEL_TYPES


def is_classical_model_type(model_type: str) -> bool:
    return model_type in CLASSICAL_MODEL_TYPES


def default_feature_set_for_model(model_type: str) -> str:
    if model_type == "pls_delta":
        return "fs0_raw_log1p"
    if model_type in {"svr_pca_delta", "krr_pca_delta", "gbm_pca_delta"}:
        return "fs3_pca_inputs"
    return "fs0_raw_log1p"


def default_target_representation_for_model(model_type: str) -> str:
    if model_type == "pls_delta":
        return "delta"
    if model_type in {"svr_pca_delta", "krr_pca_delta", "gbm_pca_delta"}:
        return "delta_pca"
    return "delta"


def _require_sklearn() -> tuple[Any, Any]:
    try:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "scikit-learn is required for classical correction baselines and feature pipelines."
        ) from exc
    return PCA, StandardScaler


def _validate_window_length(window_length: int, polyorder: int) -> int:
    resolved = max(int(window_length), 3)
    if resolved % 2 == 0:
        resolved += 1
    minimum = max(int(polyorder) + 2, 3)
    if minimum % 2 == 0:
        minimum += 1
    return max(resolved, minimum)


def _savgol_coefficients(window_length: int, polyorder: int, *, deriv: int = 0, delta: float = 1.0) -> np.ndarray:
    if polyorder >= window_length:
        raise ValueError(f"polyorder ({polyorder}) must be smaller than window_length ({window_length}).")
    half = window_length // 2
    positions = np.arange(-half, half + 1, dtype=np.float64)
    vandermonde = np.vander(positions, polyorder + 1, increasing=True)
    pseudo_inverse = np.linalg.pinv(vandermonde)
    coefficients = pseudo_inverse[deriv] * factorial(deriv) / (delta ** deriv)
    return np.asarray(coefficients[::-1], dtype=np.float64)


def _apply_row_filter(matrix: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    radius = coefficients.shape[0] // 2
    if radius <= 0:
        return matrix.astype(np.float64, copy=True)
    padded = np.pad(matrix, ((0, 0), (radius, radius)), mode="edge")
    filtered = [
        np.convolve(row, coefficients, mode="valid")
        for row in padded
    ]
    return np.asarray(filtered, dtype=np.float64)


def savgol_first_derivative(matrix: np.ndarray, *, window_length: int, polyorder: int) -> np.ndarray:
    resolved_window = _validate_window_length(window_length, polyorder)
    coefficients = _savgol_coefficients(resolved_window, polyorder, deriv=1)
    return _apply_row_filter(np.asarray(matrix, dtype=np.float64), coefficients)


@dataclass
class FittedFeaturePipeline:
    feature_set: str
    target_representation: str
    input_pre_pca_scaler: Any | None
    input_pca: Any | None
    input_scaler: Any | None
    target_pca: Any | None
    target_scaler: Any | None
    sg_window_length: int
    sg_polyorder: int
    input_feature_dim: int
    target_feature_dim: int
    base_input_dim: int

    def to_summary(self) -> dict[str, Any]:
        return {
            "feature_set": self.feature_set,
            "target_representation": self.target_representation,
            "sg_window_length": self.sg_window_length,
            "sg_polyorder": self.sg_polyorder,
            "input_feature_dim": self.input_feature_dim,
            "target_feature_dim": self.target_feature_dim,
            "base_input_dim": self.base_input_dim,
            "input_pca_components": (
                int(self.input_pca.n_components_) if self.input_pca is not None and hasattr(self.input_pca, "n_components_") else None
            ),
            "target_pca_components": (
                int(self.target_pca.n_components_) if self.target_pca is not None and hasattr(self.target_pca, "n_components_") else None
            ),
        }


def _resolved_input_pca_components(requested: int, x: np.ndarray) -> int:
    return max(1, min(int(requested), int(x.shape[0]), int(x.shape[1])))


def _resolved_target_pca_components(requested: int, y: np.ndarray) -> int:
    return max(1, min(int(requested), int(y.shape[0]), int(y.shape[1])))


def _base_features(
    log_inputs: np.ndarray,
    *,
    feature_set: str,
    sg_window_length: int,
    sg_polyorder: int,
    input_pre_pca_scaler: Any | None = None,
    input_pca: Any | None = None,
) -> np.ndarray:
    working = np.asarray(log_inputs, dtype=np.float64)
    if feature_set == "fs0_raw_log1p":
        return working
    if feature_set == "fs2_sg_derivative":
        return savgol_first_derivative(
            working,
            window_length=sg_window_length,
            polyorder=sg_polyorder,
        )
    if feature_set == "fs3_pca_inputs":
        if input_pre_pca_scaler is None or input_pca is None:
            raise ValueError("input_pre_pca_scaler and input_pca are required for fs3_pca_inputs.")
        scaled = input_pre_pca_scaler.transform(working)
        return input_pca.transform(scaled)
    raise ValueError(f"Unsupported feature_set '{feature_set}'. Expected one of {list(FEATURE_SETS)}.")


def fit_feature_pipeline(
    train_log_inputs: np.ndarray,
    train_delta: np.ndarray,
    train_conditioning: np.ndarray,
    *,
    feature_set: str,
    target_representation: str,
    input_pca_components: int,
    target_pca_components: int,
    sg_window_length: int,
    sg_polyorder: int,
) -> tuple[FittedFeaturePipeline, np.ndarray, np.ndarray]:
    PCA, StandardScaler = _require_sklearn()
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unsupported feature_set '{feature_set}'. Expected one of {list(FEATURE_SETS)}.")
    if target_representation not in TARGET_REPRESENTATIONS:
        raise ValueError(
            f"Unsupported target_representation '{target_representation}'. "
            f"Expected one of {list(TARGET_REPRESENTATIONS)}."
        )

    input_pre_pca_scaler = None
    input_pca = None
    if feature_set == "fs3_pca_inputs":
        input_pre_pca_scaler = StandardScaler()
        scaled_inputs = input_pre_pca_scaler.fit_transform(np.asarray(train_log_inputs, dtype=np.float64))
        resolved_components = _resolved_input_pca_components(input_pca_components, scaled_inputs)
        input_pca = PCA(n_components=resolved_components, svd_solver="full")
        base_train_features = input_pca.fit_transform(scaled_inputs)
    else:
        base_train_features = _base_features(
            train_log_inputs,
            feature_set=feature_set,
            sg_window_length=sg_window_length,
            sg_polyorder=sg_polyorder,
        )

    conditioning = np.asarray(train_conditioning, dtype=np.float64)
    if conditioning.ndim == 1:
        conditioning = conditioning.reshape(-1, 1)
    combined_train_features = (
        np.concatenate([base_train_features, conditioning], axis=1)
        if conditioning.size > 0
        else base_train_features
    )
    input_scaler = StandardScaler()
    train_features = input_scaler.fit_transform(combined_train_features)

    target_pca = None
    if target_representation == "delta_pca":
        resolved_target_components = _resolved_target_pca_components(target_pca_components, np.asarray(train_delta, dtype=np.float64))
        target_pca = PCA(n_components=resolved_target_components, svd_solver="full")
        target_base = target_pca.fit_transform(np.asarray(train_delta, dtype=np.float64))
    else:
        target_base = np.asarray(train_delta, dtype=np.float64)

    target_scaler = StandardScaler()
    train_targets = target_scaler.fit_transform(target_base)
    pipeline = FittedFeaturePipeline(
        feature_set=feature_set,
        target_representation=target_representation,
        input_pre_pca_scaler=input_pre_pca_scaler,
        input_pca=input_pca,
        input_scaler=input_scaler,
        target_pca=target_pca,
        target_scaler=target_scaler,
        sg_window_length=int(_validate_window_length(sg_window_length, sg_polyorder)),
        sg_polyorder=int(sg_polyorder),
        input_feature_dim=int(train_features.shape[1]),
        target_feature_dim=int(train_targets.shape[1]),
        base_input_dim=int(base_train_features.shape[1]),
    )
    return pipeline, train_features.astype(np.float64, copy=False), train_targets.astype(np.float64, copy=False)


def transform_feature_inputs(
    log_inputs: np.ndarray,
    conditioning: np.ndarray,
    *,
    pipeline: FittedFeaturePipeline,
) -> np.ndarray:
    base = _base_features(
        log_inputs,
        feature_set=pipeline.feature_set,
        sg_window_length=pipeline.sg_window_length,
        sg_polyorder=pipeline.sg_polyorder,
        input_pre_pca_scaler=pipeline.input_pre_pca_scaler,
        input_pca=pipeline.input_pca,
    )
    conditioning_array = np.asarray(conditioning, dtype=np.float64)
    if conditioning_array.ndim == 1:
        conditioning_array = conditioning_array.reshape(-1, 1)
    combined = (
        np.concatenate([base, conditioning_array], axis=1)
        if conditioning_array.size > 0
        else base
    )
    return pipeline.input_scaler.transform(combined).astype(np.float64, copy=False)


def transform_feature_targets(delta: np.ndarray, *, pipeline: FittedFeaturePipeline) -> np.ndarray:
    working = np.asarray(delta, dtype=np.float64)
    if pipeline.target_pca is not None:
        working = pipeline.target_pca.transform(working)
    return pipeline.target_scaler.transform(working).astype(np.float64, copy=False)


def inverse_transform_feature_targets(prediction: np.ndarray, *, pipeline: FittedFeaturePipeline) -> np.ndarray:
    working = np.asarray(prediction, dtype=np.float64)
    if working.ndim == 1:
        working = working.reshape(1, -1)
    working = pipeline.target_scaler.inverse_transform(working)
    if pipeline.target_pca is not None:
        working = pipeline.target_pca.inverse_transform(working)
    return working.astype(np.float32, copy=False)
