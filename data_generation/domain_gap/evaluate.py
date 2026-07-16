from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from data_generation.data import load_pair_bundle
from data_generation.training import load_model_from_checkpoint, predict_for_indices, save_json
from regression.domain.classifiers import (
    build_domain_classification_problem,
    train_cnn_classifier,
    train_sklearn_classifier,
)


DEFAULT_CLASSIFIERS: tuple[str, ...] = ("logistic_regression", "svm", "xgboost", "mlp", "cnn")


def evaluate_domain_gap_suite(
    real_features: np.ndarray,
    other_features: np.ndarray,
    *,
    model_names: tuple[str, ...] = DEFAULT_CLASSIFIERS,
    seed: int = 42,
) -> dict[str, object]:
    x, y = build_domain_classification_problem(real_features, other_features)
    rows: list[dict[str, object]] = []
    for model_name in model_names:
        try:
            if model_name == "cnn":
                result = train_cnn_classifier(x, y, epochs=5, seed=seed)
            else:
                result = train_sklearn_classifier(model_name, x, y, seed=seed)
            rows.append(
                {
                    "model_name": model_name,
                    "status": "ok",
                    "metrics": result.metrics,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "model_name": model_name,
                    "status": "error",
                    "error": str(exc),
                }
            )
    successful = [row for row in rows if row["status"] == "ok"]
    return {
        "n_real": int(real_features.shape[0]),
        "n_other": int(other_features.shape[0]),
        "classifiers": rows,
        "best_accuracy": float(max((row["metrics"]["accuracy"] for row in successful), default=0.0)),
        "best_roc_auc": float(max((row["metrics"].get("roc_auc", 0.0) for row in successful), default=0.0)),
    }


def evaluate_checkpoint_domain_gap(
    checkpoint_path: Path,
    *,
    pair_dill: Path | None = None,
    output_path: Path | None = None,
    max_pairs: int | None = None,
    model_names: tuple[str, ...] = DEFAULT_CLASSIFIERS,
    seed: int = 42,
) -> dict[str, object]:
    checkpoint, model = load_model_from_checkpoint(checkpoint_path, device="cpu")
    config_payload = checkpoint["config"]
    resolved_pair_dill = Path(str(pair_dill or config_payload["pair_dill"]))
    bundle = load_pair_bundle(
        resolved_pair_dill,
        counts_length=int(config_payload["counts_length"]),
        channel_start=int(config_payload.get("channel_start", 0)),
        channel_stop=int(config_payload.get("channel_stop", int(config_payload["counts_length"]) - 1)),
        max_pairs=max_pairs,
        seed=seed,
        excluded_pair_ids=set(str(pair_id) for pair_id in config_payload.get("excluded_pair_ids", [])),
    )
    predictions = predict_for_indices(
        model,
        bundle,
        np.arange(len(bundle), dtype=np.int64),
        alpha_shrinkage=float(checkpoint.get("alpha_shrinkage", 1.0)),
        input_scaling_stats=checkpoint.get("input_scaling_stats"),
        conditioning_mode=str(config_payload.get("conditioning_mode", "none")),
        batch_size=int(config_payload["batch_size"]),
        num_workers=0,
        device=torch.device("cpu"),
    )
    real = bundle.real_counts_log1p
    simulated = bundle.simulated_counts_log1p
    improved = predictions.corrected_counts_log1p

    report = {
        "checkpoint_path": str(checkpoint_path),
        "pair_dill": str(resolved_pair_dill),
        "real_vs_simulated": evaluate_domain_gap_suite(real, simulated, model_names=model_names, seed=seed),
        "real_vs_improved_simulated": evaluate_domain_gap_suite(real, improved, model_names=model_names, seed=seed),
    }
    if output_path is not None:
        save_json(output_path, report)
    return report
