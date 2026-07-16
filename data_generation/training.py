from __future__ import annotations

import copy
import json
import random
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.data import (
    DEFAULT_CHANNEL_START,
    DEFAULT_CHANNEL_STOP,
    PairBundle,
    fit_input_scaling_stats,
    load_pair_bundle,
    split_pair_indices,
    transform_log1p_inputs,
)
from data_generation.classical import ClassicalCorrectionModel, fit_classical_estimator
from data_generation.features import (
    available_feature_sets,
    available_target_representations,
    default_feature_set_for_model,
    default_target_representation_for_model,
    fit_feature_pipeline,
    is_classical_model_type,
)
from data_generation.manifests import build_pair_dataset_manifest, write_pair_dataset_manifest
from data_generation.models import available_model_types, build_model


DEFAULT_PAIR_DILL = Path("data/dills/real_sim_pairs.dill")
DEFAULT_RUNS_DIR = Path("data_generation/runs")
DEFAULT_OUTPUTS_DIR = Path("data_generation/outputs")
DEFAULT_STUDIES_DIR = Path("data_generation/studies")


@dataclass
class EpochResult:
    loss: float
    metrics: dict[str, float]


@dataclass
class PredictionBundle:
    pair_ids: list[str]
    channel_start: int
    channel_stop: int
    simulated_counts_log1p: np.ndarray
    real_counts_log1p: np.ndarray
    delta_true: np.ndarray
    delta_pred: np.ndarray
    corrected_counts_log1p: np.ndarray
    alpha_shrinkage: float
    metrics: dict[str, float]
    sample_metrics: list[dict[str, object]]
    channel_metrics: dict[str, np.ndarray]


@dataclass
class TrainingConfig:
    pair_dill: Path = DEFAULT_PAIR_DILL
    counts_length: int = 2**14
    channel_start: int = DEFAULT_CHANNEL_START
    channel_stop: int = DEFAULT_CHANNEL_STOP
    max_pairs: int | None = None
    model_type: str = "split_background_peak"
    hidden_dim: int = 256
    latent_dim: int = 128
    conditioning_mode: str = "none"
    input_scaling_mode: str = "log1p"
    feature_set: str | None = None
    target_representation: str | None = None
    input_pca_components: int = 32
    target_pca_components: int = 16
    sg_window_length: int = 11
    sg_polyorder: int = 3
    pls_components: int = 16
    svr_c: float = 10.0
    svr_epsilon: float = 0.01
    svr_kernel: str = "rbf"
    svr_gamma: float = 1e-3
    krr_alpha: float = 1.0
    krr_kernel: str = "rbf"
    krr_gamma: float = 1e-3
    gbm_n_estimators: int = 200
    gbm_learning_rate: float = 0.05
    gbm_max_depth: int = 3
    excluded_pair_ids: tuple[str, ...] = ()
    posthoc_alpha_mode: str = "global"
    beta_kl: float = 1e-3
    diffusion_steps: int = 32
    diffusion_beta_schedule: str = "cosine"
    diffusion_target_scale_mode: str = "train_rms"
    batch_size: int = 8
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-5
    loss_name: str = "mse"
    smoothness_lambda: float = 1e-4
    val_fraction: float = 0.1
    test_fraction: float = 0.2
    seed: int = 42
    num_workers: int = 0
    patience: int = 20
    test_eval_interval: int = 10
    split_manifest_path: Path | None = None
    run_name: str | None = None
    output_root: Path = DEFAULT_RUNS_DIR
    save_checkpoints: bool = True
    smoke: bool = False

    def normalized(self) -> "TrainingConfig":
        resolved = TrainingConfig(**asdict(self))
        resolved.pair_dill = Path(resolved.pair_dill)
        resolved.output_root = Path(resolved.output_root)
        resolved.split_manifest_path = Path(resolved.split_manifest_path) if resolved.split_manifest_path is not None else None
        resolved.channel_start = int(resolved.channel_start)
        resolved.channel_stop = int(resolved.channel_stop)
        if resolved.channel_start < 0:
            raise ValueError(f"channel_start must be non-negative, got {resolved.channel_start}.")
        if resolved.channel_stop < resolved.channel_start:
            raise ValueError(
                f"channel_stop must be greater than or equal to channel_start, got {resolved.channel_stop} < {resolved.channel_start}."
            )
        resolved.counts_length = resolved.channel_stop - resolved.channel_start + 1
        resolved.feature_set = resolved.feature_set or default_feature_set_for_model(resolved.model_type)
        resolved.target_representation = (
            resolved.target_representation or default_target_representation_for_model(resolved.model_type)
        )
        if resolved.feature_set not in available_feature_sets():
            raise ValueError(
                f"Unsupported feature_set '{resolved.feature_set}'. "
                f"Expected one of {list(available_feature_sets())}."
            )
        if resolved.target_representation not in available_target_representations():
            raise ValueError(
                f"Unsupported target_representation '{resolved.target_representation}'. "
                f"Expected one of {list(available_target_representations())}."
            )
        resolved.sg_window_length = max(int(resolved.sg_window_length), 3)
        if resolved.sg_window_length % 2 == 0:
            resolved.sg_window_length += 1
        resolved.sg_polyorder = max(1, int(resolved.sg_polyorder))
        resolved.input_pca_components = max(1, int(resolved.input_pca_components))
        resolved.target_pca_components = max(1, int(resolved.target_pca_components))
        resolved.pls_components = max(1, int(resolved.pls_components))
        resolved.excluded_pair_ids = tuple(str(pair_id) for pair_id in resolved.excluded_pair_ids)
        if resolved.posthoc_alpha_mode not in {"global", "none", "auto"}:
            raise ValueError(
                f"Unsupported posthoc_alpha_mode '{resolved.posthoc_alpha_mode}'. "
                "Expected one of ['global', 'none', 'auto']."
            )
        resolved.diffusion_steps = max(2, int(resolved.diffusion_steps))
        if resolved.diffusion_beta_schedule not in {"linear", "cosine"}:
            raise ValueError(
                f"Unsupported diffusion_beta_schedule '{resolved.diffusion_beta_schedule}'. "
                "Expected one of ['linear', 'cosine']."
            )
        if resolved.diffusion_target_scale_mode not in {"none", "train_rms"}:
            raise ValueError(
                f"Unsupported diffusion_target_scale_mode '{resolved.diffusion_target_scale_mode}'. "
                "Expected one of ['none', 'train_rms']."
            )
        if resolved.smoke:
            resolved.max_pairs = 16 if resolved.max_pairs is None else min(resolved.max_pairs, 16)
            resolved.batch_size = min(resolved.batch_size, 4)
            resolved.epochs = min(resolved.epochs, 1)
            resolved.hidden_dim = min(resolved.hidden_dim, 64)
            resolved.latent_dim = min(resolved.latent_dim, 32)
            resolved.diffusion_steps = min(resolved.diffusion_steps, 4)
            resolved.patience = min(resolved.patience, 1)
        else:
            resolved.max_pairs = None
        return resolved


@dataclass
class TrainingArtifacts:
    run_dir: Path
    checkpoint_path: Path | None
    config: TrainingConfig
    pair_bundle: PairBundle
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    history: list[dict[str, object]]
    best_epoch: int
    best_val_loss: float
    alpha_shrinkage: float
    input_scaling_stats: dict[str, float | str]
    validation: EpochResult
    test: EpochResult
    validation_predictions: PredictionBundle
    test_predictions: PredictionBundle
    best_model_state_dict: dict[str, torch.Tensor] | None
    device: str

    def to_metrics_payload(self) -> dict[str, object]:
        return {
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "alpha_shrinkage": self.alpha_shrinkage,
            "input_scaling_mode": self.config.input_scaling_mode,
            "posthoc_alpha_mode": self.config.posthoc_alpha_mode,
            "resolved_posthoc_alpha_mode": resolve_posthoc_alpha_mode(self.config),
            "input_scaling_stats": self.input_scaling_stats,
            "n_pairs": len(self.pair_bundle),
            "channel_start": self.config.channel_start,
            "channel_stop": self.config.channel_stop,
            "channel_count": self.config.counts_length,
            "split_summary": {
                "train": int(self.train_indices.shape[0]),
                "val": int(self.val_indices.shape[0]),
                "test": int(self.test_indices.shape[0]),
            },
            "model_type": self.config.model_type,
            "loss_name": self.config.loss_name,
            "conditioning_mode": self.config.conditioning_mode,
            "feature_set": self.config.feature_set,
            "target_representation": self.config.target_representation,
            "diffusion_beta_schedule": self.config.diffusion_beta_schedule,
            "diffusion_target_scale_mode": self.config.diffusion_target_scale_mode,
            "excluded_pair_ids": list(self.config.excluded_pair_ids),
            "validation": asdict(self.validation),
            "test": asdict(self.test),
            "validation_prediction_summary": prediction_bundle_to_dict(self.validation_predictions),
            "test_prediction_summary": prediction_bundle_to_dict(self.test_predictions),
            "device": self.device,
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path is not None else None,
        }


class PairTensorDataset(Dataset):
    def __init__(self, model_inputs: np.ndarray, delta: np.ndarray, real_log: np.ndarray, conditioning: np.ndarray):
        self.model_inputs = torch.as_tensor(model_inputs, dtype=torch.float32)
        self.delta = torch.as_tensor(delta, dtype=torch.float32)
        self.real_log = torch.as_tensor(real_log, dtype=torch.float32)
        self.conditioning = torch.as_tensor(conditioning, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.model_inputs.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.model_inputs[index], self.delta[index], self.real_log[index], self.conditioning[index]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


DETAILED_DELTA_ARTIFACT_FILENAMES = (
    "validation_predictions.json",
    "test_predictions.json",
    "validation_channel_errors.json",
    "test_channel_errors.json",
)


def compact_delta_metrics_payload(payload: dict[str, object]) -> dict[str, object]:
    compacted = copy.deepcopy(payload)
    for key in ("validation_prediction_summary", "test_prediction_summary"):
        summary = compacted.get(key)
        if isinstance(summary, dict):
            summary.pop("sample_metrics", None)
    return compacted


def artifact_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(child.stat().st_size for child in path.rglob("*") if child.is_file())


def prune_detailed_delta_artifacts(run_dir: Path) -> list[dict[str, object]]:
    removed: list[dict[str, object]] = []
    for name in DETAILED_DELTA_ARTIFACT_FILENAMES:
        path = run_dir / name
        if not path.exists():
            continue
        size_bytes = artifact_size_bytes(path)
        path.unlink()
        removed.append(
            {
                "path": str(path),
                "artifact_type": "file",
                "size_bytes": size_bytes,
                "reason": "detailed per-sample/channel diagnostics omitted by minimal artifact retention",
            }
        )
    figures_dir = run_dir / "figures"
    if figures_dir.exists():
        size_bytes = artifact_size_bytes(figures_dir)
        shutil.rmtree(figures_dir)
        removed.append(
            {
                "path": str(figures_dir),
                "artifact_type": "directory",
                "size_bytes": size_bytes,
                "reason": "diagnostic figures omitted by minimal artifact retention",
            }
        )
    return removed


def config_to_dict(config: TrainingConfig) -> dict[str, object]:
    return {key: _jsonable(value) for key, value in asdict(config).items()}


def build_run_dir(output_root: Path, run_name: str | None, *, prefix: str = "sim_to_real_delta") -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    resolved_name = run_name or f"{prefix}_{timestamp}"
    run_dir = output_root / resolved_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _loader_for_indices(
    pair_bundle: PairBundle,
    model_inputs: np.ndarray,
    indices: np.ndarray,
    *,
    conditioning_mode: str,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = PairTensorDataset(
        model_inputs[indices],
        pair_bundle.delta[indices],
        pair_bundle.real_counts_log1p[indices],
        pair_bundle.conditioning(conditioning_mode)[indices],
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def _safe_rmse(mse: float) -> float:
    return float(np.sqrt(max(mse, 0.0)))


def _global_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    denominator = float(np.sum((true - np.mean(true)) ** 2))
    if denominator <= 1e-12:
        return 0.0
    numerator = float(np.sum((pred - true) ** 2))
    return float(1.0 - numerator / denominator)


def _spectral_angle_per_sample(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    numerator = np.sum(true * pred, axis=1)
    denominator = np.linalg.norm(true, axis=1) * np.linalg.norm(pred, axis=1)
    safe = np.where(denominator > 1e-12, numerator / denominator, 1.0)
    return np.arccos(np.clip(safe, -1.0, 1.0))


def _normalized_region_weights(regions: np.ndarray | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    if regions is None:
        return None, None
    peak = np.asarray(regions, dtype=np.float64)
    background = 1.0 - peak
    peak_sum = np.sum(peak, axis=1, keepdims=True)
    background_sum = np.sum(background, axis=1, keepdims=True)
    peak_weights = np.where(peak_sum > 1e-12, peak / peak_sum, 0.0)
    background_weights = np.where(background_sum > 1e-12, background / background_sum, 0.0)
    return peak_weights, background_weights


def _weighted_mae_per_sample(error: np.ndarray, weights: np.ndarray | None) -> np.ndarray | None:
    if weights is None:
        return None
    return np.sum(np.abs(np.asarray(error, dtype=np.float64)) * weights, axis=1)


def _delta_metrics(
    delta_pred: np.ndarray,
    delta_true: np.ndarray,
    simulated_input: np.ndarray,
    corrected_pred: np.ndarray,
    real_true: np.ndarray,
    peak_regions: np.ndarray | None = None,
) -> dict[str, float]:
    delta_error = delta_pred - delta_true
    uncorrected_error = simulated_input - real_true
    corrected_error = corrected_pred - real_true
    delta_sample_mse = np.mean(np.square(delta_error), axis=1)
    delta_sample_mae = np.mean(np.abs(delta_error), axis=1)
    delta_sample_linf = np.max(np.abs(delta_error), axis=1)
    uncorrected_sample_mse = np.mean(np.square(uncorrected_error), axis=1)
    uncorrected_sample_mae = np.mean(np.abs(uncorrected_error), axis=1)
    uncorrected_sample_linf = np.max(np.abs(uncorrected_error), axis=1)
    corrected_sample_mse = np.mean(np.square(corrected_error), axis=1)
    corrected_sample_mae = np.mean(np.abs(corrected_error), axis=1)
    corrected_sample_linf = np.max(np.abs(corrected_error), axis=1)
    uncorrected_mse = float(np.mean(np.square(uncorrected_error)))
    corrected_mse = float(np.mean(np.square(corrected_error)))
    delta_linf = float(np.mean(delta_sample_linf))
    uncorrected_linf = float(np.mean(uncorrected_sample_linf))
    corrected_linf = float(np.mean(corrected_sample_linf))
    uncorrected_sam = _spectral_angle_per_sample(real_true, simulated_input)
    corrected_sam = _spectral_angle_per_sample(real_true, corrected_pred)
    peak_weights, background_weights = _normalized_region_weights(peak_regions)
    uncorrected_peak_mae = _weighted_mae_per_sample(uncorrected_error, peak_weights)
    corrected_peak_mae = _weighted_mae_per_sample(corrected_error, peak_weights)
    uncorrected_background_mae = _weighted_mae_per_sample(uncorrected_error, background_weights)
    corrected_background_mae = _weighted_mae_per_sample(corrected_error, background_weights)
    metrics = {
        "delta_mse": float(np.mean(delta_sample_mse)),
        "delta_mae": float(np.mean(delta_sample_mae)),
        "delta_linf": delta_linf,
        "delta_median_mse": float(np.median(delta_sample_mse)),
        "delta_median_mae": float(np.median(delta_sample_mae)),
        "delta_median_linf": float(np.median(delta_sample_linf)),
        "uncorrected_mse": uncorrected_mse,
        "uncorrected_mae": float(np.mean(uncorrected_sample_mae)),
        "uncorrected_linf": uncorrected_linf,
        "uncorrected_median_mse": float(np.median(uncorrected_sample_mse)),
        "uncorrected_median_mae": float(np.median(uncorrected_sample_mae)),
        "uncorrected_median_linf": float(np.median(uncorrected_sample_linf)),
        "corrected_mse": corrected_mse,
        "corrected_rmse": _safe_rmse(corrected_mse),
        "corrected_r2": _global_r2(real_true, corrected_pred),
        "corrected_mae": float(np.mean(corrected_sample_mae)),
        "corrected_linf": corrected_linf,
        "corrected_sam": float(np.mean(corrected_sam)),
        "corrected_median_mse": float(np.median(corrected_sample_mse)),
        "corrected_median_mae": float(np.median(corrected_sample_mae)),
        "corrected_median_linf": float(np.median(corrected_sample_linf)),
        "mse_improvement": uncorrected_mse - corrected_mse,
        "relative_mse_improvement": (
            float((uncorrected_mse - corrected_mse) / uncorrected_mse) if uncorrected_mse > 0 else 0.0
        ),
        "median_mse_improvement": float(np.median(uncorrected_sample_mse) - np.median(corrected_sample_mse)),
        "linf_improvement": uncorrected_linf - corrected_linf,
        "relative_linf_improvement": (
            float((uncorrected_linf - corrected_linf) / uncorrected_linf) if uncorrected_linf > 0 else 0.0
        ),
        "median_linf_improvement": float(np.median(uncorrected_sample_linf) - np.median(corrected_sample_linf)),
        "mae_improvement": float(np.mean(uncorrected_sample_mae) - np.mean(corrected_sample_mae)),
        "median_mae_improvement": float(np.median(uncorrected_sample_mae) - np.median(corrected_sample_mae)),
        "uncorrected_rmse": _safe_rmse(uncorrected_mse),
        "uncorrected_r2": _global_r2(real_true, simulated_input),
        "uncorrected_sam": float(np.mean(uncorrected_sam)),
    }
    if uncorrected_peak_mae is not None and corrected_peak_mae is not None:
        metrics.update(
            {
                "uncorrected_peak_mae": float(np.mean(uncorrected_peak_mae)),
                "corrected_peak_mae": float(np.mean(corrected_peak_mae)),
                "peak_mae_improvement": float(np.mean(uncorrected_peak_mae) - np.mean(corrected_peak_mae)),
            }
        )
    if uncorrected_background_mae is not None and corrected_background_mae is not None:
        metrics.update(
            {
                "uncorrected_background_mae": float(np.mean(uncorrected_background_mae)),
                "corrected_background_mae": float(np.mean(corrected_background_mae)),
                "background_mae_improvement": float(
                    np.mean(uncorrected_background_mae) - np.mean(corrected_background_mae)
                ),
            }
        )
    return metrics


def _sample_metric_rows(
    *,
    pair_ids: list[str],
    simulated_input: np.ndarray,
    corrected_pred: np.ndarray,
    real_true: np.ndarray,
    peak_regions: np.ndarray | None = None,
) -> list[dict[str, object]]:
    uncorrected_error = simulated_input - real_true
    corrected_error = corrected_pred - real_true
    uncorrected_mse = np.mean(np.square(uncorrected_error), axis=1)
    corrected_mse = np.mean(np.square(corrected_error), axis=1)
    uncorrected_mae = np.mean(np.abs(uncorrected_error), axis=1)
    corrected_mae = np.mean(np.abs(corrected_error), axis=1)
    uncorrected_linf = np.max(np.abs(uncorrected_error), axis=1)
    corrected_linf = np.max(np.abs(corrected_error), axis=1)
    uncorrected_sam = _spectral_angle_per_sample(real_true, simulated_input)
    corrected_sam = _spectral_angle_per_sample(real_true, corrected_pred)
    peak_weights, background_weights = _normalized_region_weights(peak_regions)
    uncorrected_peak_mae = _weighted_mae_per_sample(uncorrected_error, peak_weights)
    corrected_peak_mae = _weighted_mae_per_sample(corrected_error, peak_weights)
    uncorrected_background_mae = _weighted_mae_per_sample(uncorrected_error, background_weights)
    corrected_background_mae = _weighted_mae_per_sample(corrected_error, background_weights)
    rows: list[dict[str, object]] = []
    for index, pair_id in enumerate(pair_ids):
        row = {
            "pair_id": pair_id,
            "uncorrected_mse": float(uncorrected_mse[index]),
            "corrected_mse": float(corrected_mse[index]),
            "uncorrected_rmse": _safe_rmse(float(uncorrected_mse[index])),
            "corrected_rmse": _safe_rmse(float(corrected_mse[index])),
            "uncorrected_mae": float(uncorrected_mae[index]),
            "corrected_mae": float(corrected_mae[index]),
            "uncorrected_linf": float(uncorrected_linf[index]),
            "corrected_linf": float(corrected_linf[index]),
            "uncorrected_sam": float(uncorrected_sam[index]),
            "corrected_sam": float(corrected_sam[index]),
            "mse_improvement": float(uncorrected_mse[index] - corrected_mse[index]),
            "mae_improvement": float(uncorrected_mae[index] - corrected_mae[index]),
            "linf_improvement": float(uncorrected_linf[index] - corrected_linf[index]),
            "sam_improvement": float(uncorrected_sam[index] - corrected_sam[index]),
        }
        if uncorrected_peak_mae is not None and corrected_peak_mae is not None:
            row["uncorrected_peak_mae"] = float(uncorrected_peak_mae[index])
            row["corrected_peak_mae"] = float(corrected_peak_mae[index])
            row["peak_mae_improvement"] = float(uncorrected_peak_mae[index] - corrected_peak_mae[index])
        if uncorrected_background_mae is not None and corrected_background_mae is not None:
            row["uncorrected_background_mae"] = float(uncorrected_background_mae[index])
            row["corrected_background_mae"] = float(corrected_background_mae[index])
            row["background_mae_improvement"] = float(
                uncorrected_background_mae[index] - corrected_background_mae[index]
            )
        rows.append(row)
    return rows


def _channel_metric_arrays(
    *,
    simulated_input: np.ndarray,
    corrected_pred: np.ndarray,
    real_true: np.ndarray,
) -> dict[str, np.ndarray]:
    uncorrected_error = simulated_input - real_true
    corrected_error = corrected_pred - real_true
    uncorrected_abs = np.abs(uncorrected_error)
    corrected_abs = np.abs(corrected_error)
    return {
        "uncorrected_mean_abs_error": np.mean(uncorrected_abs, axis=0),
        "corrected_mean_abs_error": np.mean(corrected_abs, axis=0),
        "mean_abs_error_improvement": np.mean(uncorrected_abs, axis=0) - np.mean(corrected_abs, axis=0),
        "uncorrected_mean_signed_error": np.mean(uncorrected_error, axis=0),
        "corrected_mean_signed_error": np.mean(corrected_error, axis=0),
    }


def channel_metrics_to_dict(channel_metrics: dict[str, np.ndarray], *, channel_start: int = 0) -> dict[str, object]:
    improvement = channel_metrics["mean_abs_error_improvement"]
    top_indices = np.argsort(improvement)[::-1][:10]
    worst_indices = np.argsort(improvement)[:10]
    return {
        "channel_start": int(channel_start),
        "channel_stop": int(channel_start + improvement.shape[0] - 1),
        "channel_metrics": {name: values.tolist() for name, values in channel_metrics.items()},
        "top_improvement_channels": [
            {"channel": int(channel_start + index), "mean_abs_error_improvement": float(improvement[index])}
            for index in top_indices.tolist()
        ],
        "largest_regression_channels": [
            {"channel": int(channel_start + index), "mean_abs_error_improvement": float(improvement[index])}
            for index in worst_indices.tolist()
        ],
    }


def prediction_bundle_to_dict(predictions: PredictionBundle) -> dict[str, object]:
    sorted_rows = sorted(predictions.sample_metrics, key=lambda row: float(row["mse_improvement"]), reverse=True)
    channel_summary = channel_metrics_to_dict(predictions.channel_metrics, channel_start=predictions.channel_start)
    return {
        "n_pairs": len(predictions.pair_ids),
        "alpha_shrinkage": predictions.alpha_shrinkage,
        "channel_start": predictions.channel_start,
        "channel_stop": predictions.channel_stop,
        "metrics": predictions.metrics,
        "top_improvements": sorted_rows[:5],
        "largest_regressions": sorted_rows[-5:],
        "sample_metrics": predictions.sample_metrics,
        "top_improvement_channels": channel_summary["top_improvement_channels"],
        "largest_regression_channels": channel_summary["largest_regression_channels"],
    }


def build_model_from_config(config: TrainingConfig) -> nn.Module:
    if is_classical_model_type(config.model_type):
        raise ValueError(f"Classical model_type '{config.model_type}' does not use torch model construction.")
    torch.set_default_dtype(torch.float32)
    return build_model(
        model_type=config.model_type,
        input_dim=config.counts_length,
        hidden_dim=config.hidden_dim,
        latent_dim=config.latent_dim,
        conditioning_dim=_conditioning_dim(config),
        beta_kl=config.beta_kl,
        diffusion_steps=config.diffusion_steps,
        diffusion_beta_schedule=config.diffusion_beta_schedule,
    ).float()


def _conditioning_dim(config: TrainingConfig) -> int:
    if config.conditioning_mode == "none":
        return 0
    if config.conditioning_mode == "metadata":
        return 3
    if config.conditioning_mode == "composition":
        return 2
    if config.conditioning_mode == "metadata_composition":
        return 5
    raise ValueError(
        f"Unsupported conditioning mode '{config.conditioning_mode}'. "
        "Expected one of ['none', 'metadata', 'composition', 'metadata_composition']."
    )


def load_model_from_checkpoint(checkpoint_path: Path, *, device: torch.device | str = "cpu") -> tuple[dict[str, object], Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("checkpoint_kind") == "classical":
        model = ClassicalCorrectionModel(
            model_type=str(checkpoint["model_type"]),
            estimator=checkpoint["estimator"],
            feature_pipeline=checkpoint["feature_pipeline"],
        )
        return checkpoint, model  # type: ignore[return-value]
    config_payload = checkpoint["config"]
    config = TrainingConfig(
        pair_dill=Path(str(config_payload["pair_dill"])),
        counts_length=int(config_payload["counts_length"]),
        channel_start=int(config_payload.get("channel_start", 0)),
        channel_stop=int(config_payload.get("channel_stop", int(config_payload["counts_length"]) - 1)),
        max_pairs=config_payload["max_pairs"],
        model_type=str(config_payload["model_type"]),
        hidden_dim=int(config_payload["hidden_dim"]),
        latent_dim=int(config_payload["latent_dim"]),
        conditioning_mode=str(config_payload.get("conditioning_mode", "none")),
        input_scaling_mode=str(config_payload.get("input_scaling_mode", "log1p")),
        feature_set=config_payload.get("feature_set"),
        target_representation=config_payload.get("target_representation"),
        input_pca_components=int(config_payload.get("input_pca_components", 32)),
        target_pca_components=int(config_payload.get("target_pca_components", 16)),
        sg_window_length=int(config_payload.get("sg_window_length", 11)),
        sg_polyorder=int(config_payload.get("sg_polyorder", 3)),
        pls_components=int(config_payload.get("pls_components", 16)),
        svr_c=float(config_payload.get("svr_c", 10.0)),
        svr_epsilon=float(config_payload.get("svr_epsilon", 0.01)),
        svr_kernel=str(config_payload.get("svr_kernel", "rbf")),
        svr_gamma=float(config_payload.get("svr_gamma", 1e-3)),
        krr_alpha=float(config_payload.get("krr_alpha", 1.0)),
        krr_kernel=str(config_payload.get("krr_kernel", "rbf")),
        krr_gamma=float(config_payload.get("krr_gamma", 1e-3)),
        gbm_n_estimators=int(config_payload.get("gbm_n_estimators", 200)),
        gbm_learning_rate=float(config_payload.get("gbm_learning_rate", 0.05)),
        gbm_max_depth=int(config_payload.get("gbm_max_depth", 3)),
        excluded_pair_ids=tuple(config_payload.get("excluded_pair_ids", [])),
        posthoc_alpha_mode=str(config_payload.get("posthoc_alpha_mode", "global")),
        beta_kl=float(config_payload.get("beta_kl", 1e-3)),
        diffusion_steps=int(config_payload.get("diffusion_steps", 32)),
        diffusion_beta_schedule=str(config_payload.get("diffusion_beta_schedule", "linear")),
        diffusion_target_scale_mode=str(config_payload.get("diffusion_target_scale_mode", "none")),
        batch_size=int(config_payload["batch_size"]),
        epochs=int(config_payload["epochs"]),
        lr=float(config_payload["lr"]),
        weight_decay=float(config_payload["weight_decay"]),
        loss_name=str(config_payload.get("loss_name", "mse")),
        smoothness_lambda=float(config_payload.get("smoothness_lambda", 0.0)),
        val_fraction=float(config_payload["val_fraction"]),
        test_fraction=float(config_payload["test_fraction"]),
        seed=int(config_payload["seed"]),
        num_workers=int(config_payload["num_workers"]),
        patience=int(config_payload["patience"]),
        test_eval_interval=int(config_payload.get("test_eval_interval", 10)),
        run_name=config_payload["run_name"],
        output_root=Path(str(config_payload["output_root"])),
        save_checkpoints=bool(config_payload["save_checkpoints"]),
        smoke=bool(config_payload["smoke"]),
    )
    model = build_model_from_config(config).to(device)
    state_dict = checkpoint["model_state_dict"]
    if config.model_type == "conditional_diffusion_1d" and "diffusion_target_scale" not in state_dict:
        state_dict = dict(state_dict)
        state_dict["diffusion_target_scale"] = torch.tensor(1.0, dtype=torch.float32)
    model.load_state_dict(state_dict)
    model.eval()
    return checkpoint, model


class MeanInfinityNormLoss(nn.Module):
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.amax(torch.abs(prediction - target), dim=1).mean()


def build_loss(config: TrainingConfig) -> nn.Module:
    if config.loss_name == "mse":
        return nn.MSELoss()
    if config.loss_name == "linf":
        return MeanInfinityNormLoss()
    raise ValueError(f"Unsupported loss_name '{config.loss_name}'. Expected one of ['mse', 'linf'].")


def second_difference_penalty(signal: torch.Tensor) -> torch.Tensor:
    if signal.shape[1] < 3:
        return signal.new_zeros(())
    diff2 = signal[:, 2:] - 2.0 * signal[:, 1:-1] + signal[:, :-2]
    return diff2.pow(2).mean()


def model_uses_internal_sample_alpha(model_type: str) -> bool:
    return model_type in {"gated_residual_autoencoder"}


def model_uses_diffusion_objective(model: nn.Module) -> bool:
    return callable(getattr(model, "diffusion_loss", None)) and callable(getattr(model, "sample_delta", None))


def resolve_posthoc_alpha_mode(config: TrainingConfig) -> str:
    if config.posthoc_alpha_mode == "auto":
        return "none" if model_uses_internal_sample_alpha(config.model_type) else "global"
    return config.posthoc_alpha_mode


def validation_selection_value(model: nn.Module, result: EpochResult) -> float:
    if model_uses_diffusion_objective(model):
        return float(result.metrics["corrected_mse"])
    return float(result.loss)


def fit_diffusion_target_scale(delta_true: np.ndarray, mode: str) -> float:
    if mode == "none":
        return 1.0
    if mode == "train_rms":
        delta = np.asarray(delta_true, dtype=np.float64)
        scale = float(np.sqrt(np.mean(np.square(delta))))
        if not np.isfinite(scale) or scale <= 1e-8:
            raise ValueError(
                "Cannot fit diffusion target scale from the training split: "
                f"computed scale={scale!r}."
            )
        return scale
    raise ValueError(
        f"Unsupported diffusion_target_scale_mode '{mode}'. "
        "Expected one of ['none', 'train_rms']."
    )


def configure_diffusion_target_scale(model: nn.Module, config: TrainingConfig, train_delta: np.ndarray) -> float | None:
    if not model_uses_diffusion_objective(model):
        return None
    scale = fit_diffusion_target_scale(train_delta, config.diffusion_target_scale_mode)
    setter = getattr(model, "set_diffusion_target_scale", None)
    if setter is None:
        raise TypeError(
            f"Diffusion model '{type(model).__name__}' does not expose set_diffusion_target_scale()."
        )
    setter(scale)
    return scale


def tune_alpha_shrinkage(
    delta_pred: np.ndarray,
    delta_true: np.ndarray,
    *,
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
) -> float:
    pred_flat = np.asarray(delta_pred, dtype=np.float64).reshape(-1)
    true_flat = np.asarray(delta_true, dtype=np.float64).reshape(-1)
    denominator = float(np.dot(pred_flat, pred_flat))
    if denominator <= 1e-12:
        return 1.0
    alpha = float(np.dot(pred_flat, true_flat) / denominator)
    return float(np.clip(alpha, alpha_min, alpha_max))


def _forward_model(
    model: nn.Module,
    sim_log: torch.Tensor,
    conditioning: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
    output = model(sim_log, conditioning)
    if isinstance(output, dict):
        delta_pred = output["delta_pred"]
        aux_loss = output.get("aux_loss")
        aux_metrics = {
            key: float(value.detach().item())
            for key, value in output.items()
            if key not in {"delta_pred", "aux_loss"} and torch.is_tensor(value) and value.numel() == 1
        }
        if aux_loss is None:
            aux_loss = sim_log.new_zeros(())
        tensor_outputs = {
            key: value for key, value in output.items() if torch.is_tensor(value)
        }
        return delta_pred, aux_loss, aux_metrics, tensor_outputs
    return output, sim_log.new_zeros(()), {}, {"delta_pred": output}


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    smoothness_lambda: float,
) -> EpochResult:
    model.train()
    losses: list[float] = []
    aux_losses: list[float] = []
    smoothness_losses: list[float] = []
    diffusion_losses: list[float] = []
    diffusion_target_scales: list[float] = []
    raw_sim_rows: list[np.ndarray] = []
    delta_true_rows: list[np.ndarray] = []
    delta_pred_rows: list[np.ndarray] = []
    corrected_rows: list[np.ndarray] = []
    real_rows: list[np.ndarray] = []

    for model_input, delta_true, real_log, conditioning in loader:
        model_input = model_input.to(device)
        delta_true = delta_true.to(device)
        real_log = real_log.to(device)
        conditioning = conditioning.to(device)

        optimizer.zero_grad(set_to_none=True)
        if model_uses_diffusion_objective(model):
            loss_payload = model.diffusion_loss(model_input, delta_true, conditioning)
            loss = loss_payload["loss"]
            aux_loss = model_input.new_zeros(())
            smoothness_loss = model_input.new_zeros(())
            diffusion_losses.append(float(loss_payload["diffusion_noise_mse"].detach().item()))
            if "diffusion_target_scale" in loss_payload:
                diffusion_target_scales.append(float(loss_payload["diffusion_target_scale"].detach().item()))
        else:
            delta_pred, aux_loss, _, tensor_outputs = _forward_model(model, model_input, conditioning)
            smoothness_source = tensor_outputs.get("background_delta", delta_pred)
            smoothness_loss = second_difference_penalty(smoothness_source)
            loss = criterion(delta_pred, delta_true) + aux_loss + smoothness_lambda * smoothness_loss
        loss.backward()
        optimizer.step()

        losses.append(float(loss.item()))
        aux_losses.append(float(aux_loss.item()))
        smoothness_losses.append(float(smoothness_loss.item()))
        if model_uses_diffusion_objective(model):
            with torch.no_grad():
                delta_pred = model.sample_delta(model_input, conditioning)
        delta_pred_np = delta_pred.detach().cpu().numpy()
        delta_true_np = delta_true.detach().cpu().numpy()
        real_log_np = real_log.detach().cpu().numpy()
        raw_sim_np = real_log_np - delta_true_np
        raw_sim_rows.append(raw_sim_np)
        delta_true_rows.append(delta_true_np)
        delta_pred_rows.append(delta_pred_np)
        corrected_rows.append(raw_sim_np + delta_pred_np)
        real_rows.append(real_log_np)

    metrics = _delta_metrics(
        np.concatenate(delta_pred_rows, axis=0),
        np.concatenate(delta_true_rows, axis=0),
        np.concatenate(raw_sim_rows, axis=0),
        np.concatenate(corrected_rows, axis=0),
        np.concatenate(real_rows, axis=0),
    )
    metrics["aux_loss"] = float(np.mean(aux_losses)) if aux_losses else 0.0
    metrics["smoothness_loss"] = float(np.mean(smoothness_losses)) if smoothness_losses else 0.0
    if diffusion_losses:
        metrics["diffusion_noise_mse"] = float(np.mean(diffusion_losses))
    if diffusion_target_scales:
        metrics["diffusion_target_scale"] = float(np.mean(diffusion_target_scales))
    return EpochResult(loss=float(np.mean(losses)), metrics=metrics)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    smoothness_lambda: float,
) -> EpochResult:
    model.eval()
    losses: list[float] = []
    aux_losses: list[float] = []
    smoothness_losses: list[float] = []
    diffusion_losses: list[float] = []
    diffusion_target_scales: list[float] = []
    raw_sim_rows: list[np.ndarray] = []
    delta_true_rows: list[np.ndarray] = []
    delta_pred_rows: list[np.ndarray] = []
    corrected_rows: list[np.ndarray] = []
    real_rows: list[np.ndarray] = []

    for model_input, delta_true, real_log, conditioning in loader:
        model_input = model_input.to(device)
        delta_true = delta_true.to(device)
        real_log = real_log.to(device)
        conditioning = conditioning.to(device)

        if model_uses_diffusion_objective(model):
            loss_payload = model.diffusion_loss(model_input, delta_true, conditioning)
            loss = loss_payload["loss"]
            aux_loss = model_input.new_zeros(())
            smoothness_loss = model_input.new_zeros(())
            diffusion_losses.append(float(loss_payload["diffusion_noise_mse"].detach().item()))
            if "diffusion_target_scale" in loss_payload:
                diffusion_target_scales.append(float(loss_payload["diffusion_target_scale"].detach().item()))
            delta_pred = model.sample_delta(model_input, conditioning)
        else:
            delta_pred, aux_loss, _, tensor_outputs = _forward_model(model, model_input, conditioning)
            smoothness_source = tensor_outputs.get("background_delta", delta_pred)
            smoothness_loss = second_difference_penalty(smoothness_source)
            loss = criterion(delta_pred, delta_true) + aux_loss + smoothness_lambda * smoothness_loss
        losses.append(float(loss.item()))
        aux_losses.append(float(aux_loss.item()))
        smoothness_losses.append(float(smoothness_loss.item()))

        delta_pred_np = delta_pred.cpu().numpy()
        delta_true_np = delta_true.cpu().numpy()
        real_log_np = real_log.cpu().numpy()
        raw_sim_np = real_log_np - delta_true_np
        raw_sim_rows.append(raw_sim_np)
        delta_true_rows.append(delta_true_np)
        delta_pred_rows.append(delta_pred_np)
        corrected_rows.append(raw_sim_np + delta_pred_np)
        real_rows.append(real_log_np)

    metrics = _delta_metrics(
        np.concatenate(delta_pred_rows, axis=0),
        np.concatenate(delta_true_rows, axis=0),
        np.concatenate(raw_sim_rows, axis=0),
        np.concatenate(corrected_rows, axis=0),
        np.concatenate(real_rows, axis=0),
    )
    metrics["aux_loss"] = float(np.mean(aux_losses)) if aux_losses else 0.0
    metrics["smoothness_loss"] = float(np.mean(smoothness_losses)) if smoothness_losses else 0.0
    if diffusion_losses:
        metrics["diffusion_noise_mse"] = float(np.mean(diffusion_losses))
    if diffusion_target_scales:
        metrics["diffusion_target_scale"] = float(np.mean(diffusion_target_scales))
    return EpochResult(loss=float(np.mean(losses)), metrics=metrics)


def predict_for_indices(
    model: Any,
    pair_bundle: PairBundle,
    indices: np.ndarray,
    *,
    alpha_shrinkage: float,
    input_scaling_stats: dict[str, float | str] | None,
    conditioning_mode: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> PredictionBundle:
    model_inputs = transform_log1p_inputs(
        pair_bundle.simulated_counts_log1p,
        input_scaling_stats,
    )
    conditioning = pair_bundle.conditioning(conditioning_mode)[indices]
    if hasattr(model, "predict_delta"):
        raw_delta_pred = np.asarray(
            model.predict_delta(model_inputs[indices], conditioning),
            dtype=np.float32,
        )
    else:
        loader = _loader_for_indices(
            pair_bundle,
            model_inputs,
            indices,
            conditioning_mode=conditioning_mode,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
        )
        model.eval()
        delta_pred_rows: list[np.ndarray] = []
        with torch.no_grad():
            for sim_log, _, _, conditioning_batch in loader:
                sim_log = sim_log.to(device)
                conditioning_batch = conditioning_batch.to(device)
                delta_pred, _, _, _ = _forward_model(model, sim_log, conditioning_batch)
                delta_pred_rows.append(delta_pred.cpu().numpy())
        raw_delta_pred = np.concatenate(delta_pred_rows, axis=0)
    simulated_input = pair_bundle.simulated_counts_log1p[indices]
    real_true = pair_bundle.real_counts_log1p[indices]
    delta_true = pair_bundle.delta[indices]
    peak_regions = pair_bundle.peak_regions[indices] if pair_bundle.peak_regions is not None else None
    delta_pred = raw_delta_pred * float(alpha_shrinkage)
    corrected_pred = simulated_input + delta_pred
    pair_ids = [pair_bundle.pair_ids[int(index)] for index in indices.tolist()]
    return PredictionBundle(
        pair_ids=pair_ids,
        channel_start=int(pair_bundle.channel_start),
        channel_stop=int(pair_bundle.channel_stop),
        simulated_counts_log1p=simulated_input,
        real_counts_log1p=real_true,
        delta_true=delta_true,
        delta_pred=delta_pred,
        corrected_counts_log1p=corrected_pred,
        alpha_shrinkage=float(alpha_shrinkage),
        metrics=_delta_metrics(delta_pred, delta_true, simulated_input, corrected_pred, real_true, peak_regions),
        sample_metrics=_sample_metric_rows(
            pair_ids=pair_ids,
            simulated_input=simulated_input,
            corrected_pred=corrected_pred,
            real_true=real_true,
            peak_regions=peak_regions,
        ),
        channel_metrics=_channel_metric_arrays(
            simulated_input=simulated_input,
            corrected_pred=corrected_pred,
            real_true=real_true,
        ),
    )


def save_split_manifest(run_dir: Path, pair_bundle: PairBundle, *, train_indices: np.ndarray, val_indices: np.ndarray, test_indices: np.ndarray) -> None:
    def to_rows(indices: np.ndarray) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for index in indices.tolist():
            rows.append(pair_bundle.metadata_rows[int(index)])
        return rows

    save_json(
        run_dir / "splits.json",
        {
            "train": to_rows(train_indices),
            "validation": to_rows(val_indices),
            "test": to_rows(test_indices),
        },
    )


def _resolve_manifest_member_ids(items: list[object], *, split_name: str) -> list[str]:
    resolved: list[str] = []
    for item in items:
        if isinstance(item, str):
            resolved.append(item)
            continue
        if isinstance(item, dict):
            pair_id = item.get("pair_id") or item.get("sample_id")
            if pair_id is None:
                raise ValueError(
                    f"Split manifest entry for '{split_name}' must contain 'pair_id' or 'sample_id', got {item!r}."
                )
            resolved.append(str(pair_id))
            continue
        raise ValueError(
            f"Unsupported split manifest entry for '{split_name}': {item!r}. "
            "Expected a pair-id string or a row dictionary."
        )
    return resolved


def _split_indices_from_manifest(path: Path, pair_bundle: PairBundle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    splits = payload.get("splits", payload)
    if not isinstance(splits, dict):
        raise ValueError(f"Split manifest at {path} is missing a 'splits' mapping.")
    index_by_id = {str(pair_id): index for index, pair_id in enumerate(pair_bundle.pair_ids)}

    def to_indices(split_name: str) -> np.ndarray:
        raw_items = splits.get(split_name)
        if not isinstance(raw_items, list):
            raise ValueError(f"Split manifest at {path} is missing list-valued split '{split_name}'.")
        member_ids = _resolve_manifest_member_ids(raw_items, split_name=split_name)
        missing = [member_id for member_id in member_ids if member_id not in index_by_id]
        if missing:
            raise ValueError(f"Split manifest at {path} references unknown pair ids for '{split_name}': {missing[:5]}")
        return np.asarray([index_by_id[member_id] for member_id in member_ids], dtype=np.int64)

    train_indices = to_indices("train")
    val_indices = to_indices("validation")
    test_indices = to_indices("test")
    combined = np.concatenate([train_indices, val_indices, test_indices], axis=0)
    if np.unique(combined).shape[0] != combined.shape[0]:
        raise ValueError(f"Split manifest at {path} contains duplicate pair assignments.")
    if combined.shape[0] != len(pair_bundle):
        raise ValueError(
            f"Split manifest at {path} covers {combined.shape[0]} pairs, but the dataset contains {len(pair_bundle)} pairs."
        )
    return np.sort(train_indices), np.sort(val_indices), np.sort(test_indices)


def _write_pair_manifest_for_run(run_dir: Path, config: TrainingConfig, pair_bundle: PairBundle) -> None:
    manifest = build_pair_dataset_manifest(
        pair_dill=config.pair_dill,
        pair_bundle=pair_bundle,
        channel_start=config.channel_start,
        channel_stop=config.channel_stop,
        counts_length=config.counts_length,
        input_scaling_mode=config.input_scaling_mode,
        conditioning_mode=config.conditioning_mode,
        feature_set=config.feature_set,
        target_representation=config.target_representation,
        excluded_pair_ids=list(config.excluded_pair_ids),
        extras={
            "model_type": config.model_type,
        },
    )
    write_pair_dataset_manifest(run_dir / "paired_dataset_manifest.json", manifest)


def _classical_objective_metric_name(config: TrainingConfig) -> str:
    return "corrected_linf" if config.loss_name == "linf" else "corrected_mse"


def _train_classical_delta_model(
    config: TrainingConfig,
    *,
    run_dir: Path,
    pair_bundle: PairBundle,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    test_indices: np.ndarray,
    input_scaling_stats: dict[str, float | str],
) -> TrainingArtifacts:
    model_inputs = transform_log1p_inputs(
        pair_bundle.simulated_counts_log1p,
        input_scaling_stats,
    )
    conditioning = pair_bundle.conditioning(config.conditioning_mode)
    feature_pipeline, train_features, train_targets = fit_feature_pipeline(
        model_inputs[train_indices],
        pair_bundle.delta[train_indices],
        conditioning[train_indices],
        feature_set=str(config.feature_set),
        target_representation=str(config.target_representation),
        input_pca_components=config.input_pca_components,
        target_pca_components=config.target_pca_components,
        sg_window_length=config.sg_window_length,
        sg_polyorder=config.sg_polyorder,
    )
    estimator = fit_classical_estimator(
        model_type=config.model_type,
        x_train=train_features,
        y_train=train_targets,
        seed=config.seed,
        pls_components=config.pls_components,
        svr_c=config.svr_c,
        svr_epsilon=config.svr_epsilon,
        svr_kernel=config.svr_kernel,
        svr_gamma=config.svr_gamma,
        krr_alpha=config.krr_alpha,
        krr_kernel=config.krr_kernel,
        krr_gamma=config.krr_gamma,
        gbm_n_estimators=config.gbm_n_estimators,
        gbm_learning_rate=config.gbm_learning_rate,
        gbm_max_depth=config.gbm_max_depth,
    )
    model = ClassicalCorrectionModel(
        model_type=config.model_type,
        estimator=estimator,
        feature_pipeline=feature_pipeline,
    )
    validation_predictions_raw = predict_for_indices(
        model,
        pair_bundle,
        val_indices,
        alpha_shrinkage=1.0,
        input_scaling_stats=input_scaling_stats,
        conditioning_mode=config.conditioning_mode,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        device=torch.device("cpu"),
    )
    resolved_posthoc_alpha_mode = resolve_posthoc_alpha_mode(config)
    alpha_shrinkage = (
        tune_alpha_shrinkage(
            validation_predictions_raw.delta_pred,
            validation_predictions_raw.delta_true,
        )
        if resolved_posthoc_alpha_mode == "global"
        else 1.0
    )
    train_predictions = predict_for_indices(
        model,
        pair_bundle,
        train_indices,
        alpha_shrinkage=alpha_shrinkage,
        input_scaling_stats=input_scaling_stats,
        conditioning_mode=config.conditioning_mode,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        device=torch.device("cpu"),
    )
    validation_predictions = predict_for_indices(
        model,
        pair_bundle,
        val_indices,
        alpha_shrinkage=alpha_shrinkage,
        input_scaling_stats=input_scaling_stats,
        conditioning_mode=config.conditioning_mode,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        device=torch.device("cpu"),
    )
    test_predictions = predict_for_indices(
        model,
        pair_bundle,
        test_indices,
        alpha_shrinkage=alpha_shrinkage,
        input_scaling_stats=input_scaling_stats,
        conditioning_mode=config.conditioning_mode,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        device=torch.device("cpu"),
    )
    for bundle in (train_predictions, validation_predictions, test_predictions):
        bundle.metrics["aux_loss"] = 0.0
        bundle.metrics["smoothness_loss"] = 0.0
    objective_name = _classical_objective_metric_name(config)
    history = [
        {
            "epoch": 1,
            "train_loss": float(train_predictions.metrics[objective_name]),
            "val_loss": float(validation_predictions.metrics[objective_name]),
            "test_loss": float(test_predictions.metrics[objective_name]),
            "train_metrics": train_predictions.metrics,
            "val_metrics": validation_predictions.metrics,
            "test_metrics": test_predictions.metrics,
        }
    ]
    validation = EpochResult(
        loss=float(validation_predictions.metrics[objective_name]),
        metrics=dict(validation_predictions.metrics),
    )
    test = EpochResult(
        loss=float(test_predictions.metrics[objective_name]),
        metrics=dict(test_predictions.metrics),
    )
    checkpoint_path = run_dir / "best_model.pt" if config.save_checkpoints else None
    if checkpoint_path is not None:
        torch.save(
            {
                "checkpoint_kind": "classical",
                "model_type": config.model_type,
                "estimator": estimator,
                "feature_pipeline": feature_pipeline,
                "config": config_to_dict(config),
                "alpha_shrinkage": alpha_shrinkage,
                "input_scaling_stats": input_scaling_stats,
                "best_val_loss": validation.loss,
            },
            checkpoint_path,
        )
    artifacts = TrainingArtifacts(
        run_dir=run_dir,
        checkpoint_path=checkpoint_path if checkpoint_path is not None and checkpoint_path.exists() else None,
        config=config,
        pair_bundle=pair_bundle,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        history=history,
        best_epoch=1,
        best_val_loss=validation.loss,
        alpha_shrinkage=alpha_shrinkage,
        input_scaling_stats=input_scaling_stats,
        validation=validation,
        test=test,
        validation_predictions=validation_predictions,
        test_predictions=test_predictions,
        best_model_state_dict=None,
        device="cpu",
    )
    save_split_manifest(
        run_dir,
        pair_bundle,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
    )
    save_json(run_dir / "history.json", {"epochs": history})
    save_json(run_dir / "validation_predictions.json", prediction_bundle_to_dict(validation_predictions))
    save_json(run_dir / "test_predictions.json", prediction_bundle_to_dict(test_predictions))
    save_json(
        run_dir / "validation_channel_errors.json",
        channel_metrics_to_dict(validation_predictions.channel_metrics, channel_start=validation_predictions.channel_start),
    )
    save_json(
        run_dir / "test_channel_errors.json",
        channel_metrics_to_dict(test_predictions.channel_metrics, channel_start=test_predictions.channel_start),
    )
    save_json(
        run_dir / "classical_pipeline_summary.json",
        {
            "model_type": config.model_type,
            "feature_pipeline": feature_pipeline.to_summary(),
            "objective_metric": objective_name,
            "alpha_shrinkage": alpha_shrinkage,
        },
    )
    save_json(run_dir / "metrics.json", artifacts.to_metrics_payload())
    return artifacts


def train_delta_model(
    config: TrainingConfig,
    *,
    run_dir: Path | None = None,
    progress_callback: Callable[[int, EpochResult, EpochResult, EpochResult | None], None] | None = None,
) -> TrainingArtifacts:
    config = config.normalized()
    set_seed(config.seed)
    if run_dir is None:
        run_dir = build_run_dir(config.output_root, config.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "config.json", config_to_dict(config))

    pair_bundle = load_pair_bundle(
        config.pair_dill,
        counts_length=config.counts_length,
        channel_start=config.channel_start,
        channel_stop=config.channel_stop,
        max_pairs=config.max_pairs,
        seed=config.seed,
        excluded_pair_ids=set(config.excluded_pair_ids),
    )
    _write_pair_manifest_for_run(run_dir, config, pair_bundle)
    if config.split_manifest_path is not None:
        train_indices, val_indices, test_indices = _split_indices_from_manifest(config.split_manifest_path, pair_bundle)
    else:
        train_indices, val_indices, test_indices = split_pair_indices(
            len(pair_bundle),
            val_fraction=config.val_fraction,
            test_fraction=config.test_fraction,
            seed=config.seed,
        )
    input_scaling_stats = fit_input_scaling_stats(
        pair_bundle.simulated_counts_log1p[train_indices],
        config.input_scaling_mode,
    )
    if is_classical_model_type(config.model_type):
        return _train_classical_delta_model(
            config,
            run_dir=run_dir,
            pair_bundle=pair_bundle,
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices,
            input_scaling_stats=input_scaling_stats,
        )
    model_inputs = transform_log1p_inputs(
        pair_bundle.simulated_counts_log1p,
        input_scaling_stats,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    train_loader = _loader_for_indices(
        pair_bundle,
        model_inputs,
        train_indices,
        conditioning_mode=config.conditioning_mode,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = _loader_for_indices(
        pair_bundle,
        model_inputs,
        val_indices,
        conditioning_mode=config.conditioning_mode,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = _loader_for_indices(
        pair_bundle,
        model_inputs,
        test_indices,
        conditioning_mode=config.conditioning_mode,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )

    model = build_model_from_config(config).to(device)
    configure_diffusion_target_scale(model, config, pair_bundle.delta[train_indices])
    criterion = build_loss(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    history: list[dict[str, object]] = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    checkpoint_path = run_dir / "best_model.pt" if config.save_checkpoints else None

    for epoch in range(1, config.epochs + 1):
        train_result = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            smoothness_lambda=config.smoothness_lambda,
        )
        val_result = evaluate(
            model,
            val_loader,
            criterion,
            device,
            smoothness_lambda=config.smoothness_lambda,
        )
        run_test_step = config.test_eval_interval > 0 and epoch % config.test_eval_interval == 0
        test_result = (
            evaluate(
                model,
                test_loader,
                criterion,
                device,
                smoothness_lambda=config.smoothness_lambda,
            )
            if run_test_step
            else None
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_result.loss,
                "val_loss": val_result.loss,
                "test_loss": test_result.loss if test_result is not None else None,
                "train_metrics": train_result.metrics,
                "val_metrics": val_result.metrics,
                "test_metrics": test_result.metrics if test_result is not None else None,
            }
        )
        if progress_callback is not None:
            progress_callback(epoch, train_result, val_result, test_result)
        print(
            f"[epoch {epoch:03d}] "
            f"train_loss={train_result.loss:.6f} "
            f"val_loss={val_result.loss:.6f} "
            f"val_corrected_mse={val_result.metrics['corrected_mse']:.6f} "
            f"val_uncorrected_mse={val_result.metrics['uncorrected_mse']:.6f} "
            f"val_corrected_linf={val_result.metrics['corrected_linf']:.6f}"
            + (
                f" test_corrected_mse={test_result.metrics['corrected_mse']:.6f}"
                f" test_corrected_linf={test_result.metrics['corrected_linf']:.6f}"
                if test_result is not None
                else ""
            )
        )

        selection_value = validation_selection_value(model, val_result)
        if selection_value < best_val_loss:
            best_val_loss = selection_value
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            if checkpoint_path is not None:
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": config_to_dict(config),
                        "epoch": epoch,
                        "best_val_loss": best_val_loss,
                        "input_scaling_stats": input_scaling_stats,
                    },
                    checkpoint_path,
                )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                print(
                    f"Early stopping at epoch {epoch} after "
                    f"{epochs_without_improvement} validation steps without improvement."
                )
                break

    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
    elif best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    validation_raw = evaluate(
        model,
        val_loader,
        criterion,
        device,
        smoothness_lambda=config.smoothness_lambda,
    )
    test_raw = evaluate(
        model,
        test_loader,
        criterion,
        device,
        smoothness_lambda=config.smoothness_lambda,
    )
    if history and history[-1].get("test_metrics") is None:
        history[-1]["test_loss"] = test_raw.loss
        history[-1]["test_metrics"] = test_raw.metrics
    validation_predictions_raw = predict_for_indices(
        model,
        pair_bundle,
        val_indices,
        alpha_shrinkage=1.0,
        input_scaling_stats=input_scaling_stats,
        conditioning_mode=config.conditioning_mode,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        device=device,
    )
    resolved_posthoc_alpha_mode = resolve_posthoc_alpha_mode(config)
    alpha_shrinkage = (
        tune_alpha_shrinkage(
            validation_predictions_raw.delta_pred,
            validation_predictions_raw.delta_true,
        )
        if resolved_posthoc_alpha_mode == "global"
        else 1.0
    )
    validation_predictions = predict_for_indices(
        model,
        pair_bundle,
        val_indices,
        alpha_shrinkage=alpha_shrinkage,
        input_scaling_stats=input_scaling_stats,
        conditioning_mode=config.conditioning_mode,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        device=device,
    )
    test_predictions = predict_for_indices(
        model,
        pair_bundle,
        test_indices,
        alpha_shrinkage=alpha_shrinkage,
        input_scaling_stats=input_scaling_stats,
        conditioning_mode=config.conditioning_mode,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        device=device,
    )
    validation_metrics = dict(validation_predictions.metrics)
    validation_metrics["aux_loss"] = float(validation_raw.metrics.get("aux_loss", 0.0))
    validation_metrics["smoothness_loss"] = float(validation_raw.metrics.get("smoothness_loss", 0.0))
    if "diffusion_noise_mse" in validation_raw.metrics:
        validation_metrics["diffusion_noise_mse"] = float(validation_raw.metrics["diffusion_noise_mse"])
    if "diffusion_target_scale" in validation_raw.metrics:
        validation_metrics["diffusion_target_scale"] = float(validation_raw.metrics["diffusion_target_scale"])
    test_metrics = dict(test_predictions.metrics)
    test_metrics["aux_loss"] = float(test_raw.metrics.get("aux_loss", 0.0))
    test_metrics["smoothness_loss"] = float(test_raw.metrics.get("smoothness_loss", 0.0))
    if "diffusion_noise_mse" in test_raw.metrics:
        test_metrics["diffusion_noise_mse"] = float(test_raw.metrics["diffusion_noise_mse"])
    if "diffusion_target_scale" in test_raw.metrics:
        test_metrics["diffusion_target_scale"] = float(test_raw.metrics["diffusion_target_scale"])
    validation = EpochResult(loss=validation_raw.loss, metrics=validation_metrics)
    test = EpochResult(loss=test_raw.loss, metrics=test_metrics)
    if checkpoint_path is not None and checkpoint_path.exists():
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": config_to_dict(config),
                "epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "alpha_shrinkage": alpha_shrinkage,
                "input_scaling_stats": input_scaling_stats,
            },
            checkpoint_path,
        )
    artifacts = TrainingArtifacts(
        run_dir=run_dir,
        checkpoint_path=checkpoint_path if checkpoint_path is not None and checkpoint_path.exists() else None,
        config=config,
        pair_bundle=pair_bundle,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        history=history,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        alpha_shrinkage=alpha_shrinkage,
        input_scaling_stats=input_scaling_stats,
        validation=validation,
        test=test,
        validation_predictions=validation_predictions,
        test_predictions=test_predictions,
        best_model_state_dict=copy.deepcopy(best_state_dict),
        device=device.type,
    )
    save_split_manifest(
        run_dir,
        pair_bundle,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
    )
    save_json(run_dir / "history.json", {"epochs": history})
    save_json(run_dir / "validation_predictions.json", prediction_bundle_to_dict(validation_predictions))
    save_json(run_dir / "test_predictions.json", prediction_bundle_to_dict(test_predictions))
    save_json(
        run_dir / "validation_channel_errors.json",
        channel_metrics_to_dict(validation_predictions.channel_metrics, channel_start=validation_predictions.channel_start),
    )
    save_json(
        run_dir / "test_channel_errors.json",
        channel_metrics_to_dict(test_predictions.channel_metrics, channel_start=test_predictions.channel_start),
    )
    save_json(run_dir / "metrics.json", artifacts.to_metrics_payload())
    return artifacts
