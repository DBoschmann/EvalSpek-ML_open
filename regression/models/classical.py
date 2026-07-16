from __future__ import annotations

from typing import Any


def build_classical_estimator(algorithm: str, params: dict[str, Any], *, seed: int):
    if algorithm == "ridge":
        from sklearn.linear_model import Ridge

        return Ridge(alpha=float(params["alpha"]), random_state=seed)

    if algorithm == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=None if params["max_depth"] is None else int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=float(params["max_features"]),
            random_state=seed,
            n_jobs=1,
        )

    if algorithm == "svm":
        from sklearn.multioutput import MultiOutputRegressor
        from sklearn.svm import SVR

        base = SVR(
            C=float(params["C"]),
            epsilon=float(params["epsilon"]),
            kernel=str(params["kernel"]),
            gamma=str(params["gamma"]) if isinstance(params["gamma"], str) else float(params["gamma"]),
        )
        return MultiOutputRegressor(base, n_jobs=1)

    if algorithm == "xgboost":
        from sklearn.multioutput import MultiOutputRegressor
        from xgboost import XGBRegressor

        base = XGBRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            subsample=float(params["subsample"]),
            colsample_bytree=float(params["colsample_bytree"]),
            reg_lambda=float(params["reg_lambda"]),
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
            objective="reg:squarederror",
        )
        return MultiOutputRegressor(base, n_jobs=1)

    raise ValueError(f"Unsupported classical algorithm '{algorithm}'.")
