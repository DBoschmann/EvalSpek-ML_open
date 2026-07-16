from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from data_generation.features import FittedFeaturePipeline, inverse_transform_feature_targets, transform_feature_inputs


def _require_sklearn_models() -> dict[str, Any]:
    try:
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.kernel_ridge import KernelRidge
        from sklearn.multioutput import MultiOutputRegressor
        from sklearn.svm import SVR
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "scikit-learn is required for classical correction baselines."
        ) from exc
    return {
        "GradientBoostingRegressor": GradientBoostingRegressor,
        "KernelRidge": KernelRidge,
        "MultiOutputRegressor": MultiOutputRegressor,
        "PLSRegression": PLSRegression,
        "SVR": SVR,
    }


@dataclass
class ClassicalCorrectionModel:
    model_type: str
    estimator: Any
    feature_pipeline: FittedFeaturePipeline

    def eval(self) -> "ClassicalCorrectionModel":
        return self

    def predict_delta(self, simulated_counts_log1p: np.ndarray, conditioning: np.ndarray) -> np.ndarray:
        features = transform_feature_inputs(
            simulated_counts_log1p,
            conditioning,
            pipeline=self.feature_pipeline,
        )
        prediction = np.asarray(self.estimator.predict(features), dtype=np.float64)
        if prediction.ndim == 1:
            prediction = prediction.reshape(-1, 1)
        return inverse_transform_feature_targets(prediction, pipeline=self.feature_pipeline)


def fit_classical_estimator(
    *,
    model_type: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    pls_components: int,
    svr_c: float,
    svr_epsilon: float,
    svr_kernel: str,
    svr_gamma: float,
    krr_alpha: float,
    krr_kernel: str,
    krr_gamma: float,
    gbm_n_estimators: int,
    gbm_learning_rate: float,
    gbm_max_depth: int,
) -> Any:
    modules = _require_sklearn_models()
    if model_type == "pls_delta":
        resolved_components = max(1, min(int(pls_components), int(x_train.shape[0]) - 1, int(x_train.shape[1]), int(y_train.shape[1])))
        estimator = modules["PLSRegression"](
            n_components=resolved_components,
            scale=False,
        )
        estimator.fit(x_train, y_train)
        return estimator

    if model_type == "svr_pca_delta":
        base = modules["SVR"](
            C=float(svr_c),
            epsilon=float(svr_epsilon),
            kernel=str(svr_kernel),
            gamma=float(svr_gamma),
        )
        estimator = modules["MultiOutputRegressor"](base, n_jobs=1)
        estimator.fit(x_train, y_train)
        return estimator

    if model_type == "krr_pca_delta":
        estimator = modules["KernelRidge"](
            alpha=float(krr_alpha),
            kernel=str(krr_kernel),
            gamma=float(krr_gamma),
        )
        estimator.fit(x_train, y_train)
        return estimator

    if model_type == "gbm_pca_delta":
        base = modules["GradientBoostingRegressor"](
            random_state=seed,
            n_estimators=int(gbm_n_estimators),
            learning_rate=float(gbm_learning_rate),
            max_depth=int(gbm_max_depth),
            loss="squared_error",
        )
        estimator = modules["MultiOutputRegressor"](base, n_jobs=1)
        estimator.fit(x_train, y_train)
        return estimator

    raise ValueError(f"Unsupported classical model_type '{model_type}'.")
