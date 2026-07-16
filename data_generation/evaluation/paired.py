from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from data_generation.data import load_pair_bundle
from data_generation.training import (
    PredictionBundle,
    channel_metrics_to_dict,
    load_model_from_checkpoint,
    predict_for_indices,
)


def evaluate_checkpoint_on_pairs(
    checkpoint_path: Path,
    *,
    pair_dill: Path | None = None,
    max_pairs: int | None = None,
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
    return prediction_bundle_to_report(predictions, checkpoint_path=checkpoint_path, pair_dill=resolved_pair_dill)


def prediction_bundle_to_report(
    predictions: PredictionBundle,
    *,
    checkpoint_path: Path,
    pair_dill: Path,
) -> dict[str, object]:
    return {
        "checkpoint_path": str(checkpoint_path),
        "pair_dill": str(pair_dill),
        "n_pairs": len(predictions.pair_ids),
        "metrics": predictions.metrics,
        "channel_errors": channel_metrics_to_dict(predictions.channel_metrics, channel_start=predictions.channel_start),
        "sample_metrics": predictions.sample_metrics,
    }
