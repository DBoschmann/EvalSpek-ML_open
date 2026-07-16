from __future__ import annotations

import argparse
import os
import pickle
import re
import signal
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _ensure_usable_tempdir() -> None:
    try:
        tempfile.gettempdir()
        return
    except FileNotFoundError:
        pass

    candidates = [
        os.environ.get("TMPDIR"),
        f"/run/user/{os.getuid()}",
        "/dev/shm",
        "/var/tmp",
        "/tmp",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
            continue
        try:
            with tempfile.NamedTemporaryFile(dir=path):
                pass
        except OSError:
            continue
        os.environ["TMPDIR"] = str(path)
        tempfile.tempdir = str(path)
        return


_ensure_usable_tempdir()

import numpy as np
import optuna
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.data.dataset_registry import DatasetRegistry
from regression.data.manifests import read_manifest
from regression.data.scenarios import (
    REGRESSION_AND_RECONSTRUCTION_ALGORITHMS,
    REGRESSION_ONLY_ALGORITHMS,
    RegressionScenario,
    resolve_scenario,
)
from regression.data.splits import write_train_val_test_manifest
from regression.data_pipeline.exports.writer import ExportBundle, load_export_bundle
from regression.evaluation.metrics import summarize_composition_metrics, summarize_reconstruction_metrics
from regression.models.classical import build_classical_estimator
from regression.models.neural import build_neural_regressor
from regression.models.reconstructive import _dual_head_split_latent_v2_flags, build_reconstructive_model
from regression.utils.io import write_json
from regression.utils.paths import REGRESSION_V2_CHECKPOINTS_DIR, REGRESSION_V2_STUDIES_DIR, ensure_dir


DIRECT_METRICS = ("composition_mse",)
RECONSTRUCTION_METRICS = (
    "recon_global_mse",
    "recon_peak_weighted_mse",
    "recon_background_mse",
    "recon_huber",
)


def _is_dual_head_split_latent_v2(algorithm: str) -> bool:
    return algorithm.startswith("dual_head_split_latent_v2_")


@dataclass(frozen=True)
class StudySpec:
    scenario_name: str
    algorithm: str
    regression_type: str
    metric_name: str
    feature_mode: str
    study_dir: Path

    @property
    def study_name(self) -> str:
        return f"{self.scenario_name}__{self.regression_type}__{self.algorithm}__{self.metric_name}"

    @property
    def storage_url(self) -> str:
        return f"sqlite:///{self.study_dir / 'study.db'}"


@dataclass
class ScenarioData:
    scenario: RegressionScenario
    split_manifest_path: Path
    real_bundle: ExportBundle
    channel_start: int
    channel_stop: int
    channel_count: int
    train_inputs: np.ndarray
    train_targets: np.ndarray
    train_counts: np.ndarray
    train_peak_regions: np.ndarray
    val_inputs: np.ndarray
    val_targets: np.ndarray
    val_counts: np.ndarray
    val_peak_regions: np.ndarray
    test_inputs: np.ndarray
    test_targets: np.ndarray
    test_counts: np.ndarray
    test_peak_regions: np.ndarray
    pretrain_inputs: np.ndarray | None
    pretrain_targets: np.ndarray | None
    pretrain_counts: np.ndarray | None
    pretrain_peak_regions: np.ndarray | None


class TrialTimeBudgetExceeded(RuntimeError):
    pass


def slugify_version(version: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", version.strip()).strip("._")
    if not slug:
        raise ValueError(f"Version '{version}' does not produce a usable directory name.")
    return slug


def resolve_version_metadata(version: str | None) -> tuple[str | None, str | None]:
    if version is None:
        return None, None
    version_label = version.strip()
    if not version_label:
        raise ValueError("Version label must not be empty when --version is provided.")
    if not version_label.isdigit():
        raise ValueError(f"Version label must be numeric, got '{version_label}'.")
    return version_label, slugify_version(version_label)


def resolve_studies_root(studies_root: Path | None, *, version_slug: str | None) -> Path:
    if studies_root is not None:
        return Path(studies_root)
    if version_slug is not None:
        return REGRESSION_V2_CHECKPOINTS_DIR / f"studies_{version_slug}"
    return REGRESSION_V2_STUDIES_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Round-robin Optuna studies for regression.")
    parser.add_argument("--version", type=str, default=None, help="Optional version tag mirrored from the complete pipeline.")
    parser.add_argument("--studies-root", type=Path, default=None)
    parser.add_argument(
        "--warmstart-studies-root",
        type=Path,
        default=REGRESSION_V2_CHECKPOINTS_DIR / "studies_full",
        help="Root directory that holds scenario-specific transformer_regressor composition studies for optional warm-starting.",
    )
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--algorithms", nargs="*", default=None)
    parser.add_argument("--reconstruction-metrics", nargs="*", default=list(RECONSTRUCTION_METRICS))
    parser.add_argument("--feature-mode", choices=["counts_only", "peak_only", "counts_peak_fused"], default="counts_only")
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument(
        "--target-total-trials",
        type=int,
        default=None,
        help="Resume until each study reaches this total Optuna trial count instead of always adding --n-trials more.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-first", dest="smoke_first", action="store_true")
    parser.add_argument("--no-smoke-first", dest="smoke_first", action="store_false")
    parser.add_argument("--smoke-only", action="store_true", default=False)
    parser.add_argument("--smoke-max-real", type=int, default=64)
    parser.add_argument("--smoke-max-pretrain", type=int, default=128)
    parser.add_argument("--pretrain-epochs", type=int, default=50)
    parser.add_argument("--finetune-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--max-trial-minutes", type=float, default=30.0)
    parser.add_argument("--pruner-startup-trials", type=int, default=5)
    parser.add_argument("--pruner-warmup-steps", type=int, default=10)
    parser.add_argument("--pruner-interval-steps", type=int, default=5)
    parser.add_argument("--pruner-min-trials", type=int, default=3)
    parser.add_argument(
        "--min-finetune-epochs-before-prune",
        type=int,
        default=0,
        help="Do not allow Optuna pruning before this many finetune epochs have completed.",
    )
    parser.add_argument(
        "--min-finetune-epochs-before-early-stop",
        type=int,
        default=0,
        help="Do not allow patience-based early stopping before this many finetune epochs have completed.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--reconstruction-weight", type=float, default=0.1)
    parser.add_argument("--peak-weight-scale", type=float, default=2.0)
    parser.add_argument(
        "--channel-start",
        type=int,
        default=100,
        help="Inclusive zero-based start channel for spectral inputs and reconstruction targets.",
    )
    parser.add_argument(
        "--channel-stop",
        type=int,
        default=12800,
        help="Inclusive zero-based stop channel for spectral inputs and reconstruction targets.",
    )
    parser.set_defaults(smoke_first=True)
    args = parser.parse_args()
    version_label, version_slug = resolve_version_metadata(args.version)
    args.version = version_label
    args.version_slug = version_slug
    args.studies_root = resolve_studies_root(args.studies_root, version_slug=version_slug)
    return args


def _device_from_arg(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def _trial_deadline(args: argparse.Namespace) -> float | None:
    if args.smoke_only:
        return None
    if args.max_trial_minutes <= 0:
        return None
    return time.monotonic() + float(args.max_trial_minutes) * 60.0


def _raise_if_deadline_exceeded(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise TrialTimeBudgetExceeded("Trial exceeded the configured wall-clock budget.")


def _remaining_time_seconds(deadline: float | None) -> int | None:
    if deadline is None:
        return None
    return max(1, int(deadline - time.monotonic()))


def _may_prune_epoch(epoch_index: int, *, min_finetune_epochs_before_prune: int) -> bool:
    return (epoch_index + 1) >= max(0, int(min_finetune_epochs_before_prune))


def _may_early_stop_epoch(epoch_index: int, *, min_finetune_epochs_before_early_stop: int) -> bool:
    return (epoch_index + 1) >= max(0, int(min_finetune_epochs_before_early_stop))


def _fit_estimator_with_timeout(estimator, x_train: np.ndarray, y_train: np.ndarray, sample_weight: np.ndarray | None, *, time_limit_seconds: int | None):
    if time_limit_seconds is None or not hasattr(signal, "SIGALRM"):
        if sample_weight is not None:
            try:
                estimator.fit(x_train, y_train, sample_weight=sample_weight)
                return
            except TypeError:
                pass
        estimator.fit(x_train, y_train)
        return

    def _handle_alarm(_signum, _frame):
        raise TrialTimeBudgetExceeded("Estimator fit exceeded the configured wall-clock budget.")

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handle_alarm)
    signal.alarm(time_limit_seconds)
    try:
        if sample_weight is not None:
            try:
                estimator.fit(x_train, y_train, sample_weight=sample_weight)
                return
            except TypeError:
                pass
        estimator.fit(x_train, y_train)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)


def _algorithm_group(algorithm: str) -> str:
    if algorithm in REGRESSION_ONLY_ALGORITHMS:
        return "regression_only"
    if algorithm in REGRESSION_AND_RECONSTRUCTION_ALGORITHMS:
        return "regression_plus_reconstruction"
    raise KeyError(f"Unknown algorithm '{algorithm}'.")


def _study_metrics_for_algorithm(algorithm: str, reconstruction_metrics: list[str]) -> list[str]:
    if algorithm in REGRESSION_ONLY_ALGORITHMS:
        return list(DIRECT_METRICS)
    return list(reconstruction_metrics)


def build_study_specs(args: argparse.Namespace, registry: DatasetRegistry) -> list[StudySpec]:
    scenario_names = args.scenarios or [scenario.name for scenario in resolve_all_scenarios(registry)]
    algorithms = args.algorithms or [*REGRESSION_ONLY_ALGORITHMS, *REGRESSION_AND_RECONSTRUCTION_ALGORITHMS]
    specs: list[StudySpec] = []
    for scenario_name in scenario_names:
        resolve_scenario(scenario_name, registry=registry)
        for algorithm in algorithms:
            regression_type = _algorithm_group(algorithm)
            for metric_name in _study_metrics_for_algorithm(algorithm, list(args.reconstruction_metrics)):
                study_dir = ensure_dir(Path(args.studies_root) / scenario_name / regression_type / algorithm / metric_name)
                specs.append(
                    StudySpec(
                        scenario_name=scenario_name,
                        algorithm=algorithm,
                        regression_type=regression_type,
                        metric_name=metric_name,
                        feature_mode=args.feature_mode,
                        study_dir=study_dir,
                    )
                )
    return specs


def resolve_all_scenarios(registry: DatasetRegistry) -> list[RegressionScenario]:
    names = [
        "real_only",
        "simulated_pretrain_real_finetune",
        "improved_simulated_pretrain_real_finetune",
        "improved_simulated_mixed_real_train",
    ]
    return [resolve_scenario(name, registry=registry).scenario for name in names]


def _sample_id_to_index(bundle: ExportBundle) -> dict[str, int]:
    return {row["sample_id"]: index for index, row in enumerate(bundle.metadata_rows)}


def _take_rows(array: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.asarray(array[indices], copy=False)


def _validate_channel_window(*, available_channels: int, channel_start: int, channel_stop: int) -> tuple[int, int]:
    if channel_start < 0:
        raise ValueError(f"channel_start must be non-negative, got {channel_start}.")
    if channel_stop < channel_start:
        raise ValueError(
            f"channel_stop must be greater than or equal to channel_start, got {channel_stop} < {channel_start}."
        )
    if channel_stop >= available_channels:
        raise ValueError(
            f"channel_stop={channel_stop} exceeds the available channel range 0..{available_channels - 1}."
        )
    return channel_start, channel_stop


def _slice_channel_matrix(array: np.ndarray, *, channel_start: int, channel_stop: int) -> np.ndarray:
    return np.asarray(array[:, channel_start : channel_stop + 1], dtype=np.float32)


def _bundle_counts(bundle: ExportBundle, indices: np.ndarray, *, channel_start: int, channel_stop: int) -> np.ndarray:
    counts = bundle.arrays["counts_log1p"][indices]
    return _slice_channel_matrix(counts, channel_start=channel_start, channel_stop=channel_stop)


def _bundle_peak_regions(bundle: ExportBundle, indices: np.ndarray, *, channel_start: int, channel_stop: int) -> np.ndarray:
    peak_regions = bundle.arrays["peak_regions"]
    if peak_regions.shape[1] == 0:
        return np.zeros((indices.shape[0], channel_stop - channel_start + 1), dtype=np.float32)
    return _slice_channel_matrix(peak_regions[indices], channel_start=channel_start, channel_stop=channel_stop)


def _build_feature_matrix(
    bundle: ExportBundle,
    indices: np.ndarray,
    *,
    feature_mode: str,
    channel_start: int,
    channel_stop: int,
) -> np.ndarray:
    counts = _bundle_counts(bundle, indices, channel_start=channel_start, channel_stop=channel_stop)
    peaks = bundle.arrays["peak_features"][indices]
    if feature_mode == "counts_only":
        return counts
    if feature_mode == "peak_only":
        return np.asarray(peaks, dtype=np.float32)
    return np.concatenate([counts, peaks], axis=1).astype(np.float32)


def _limit_rows(array: np.ndarray | None, max_rows: int | None) -> np.ndarray | None:
    if array is None or max_rows is None:
        return array
    return array[:max_rows]


def prepare_scenario_data(
    spec: StudySpec,
    registry: DatasetRegistry,
    *,
    test_fraction: float,
    validation_fraction: float,
    seed: int,
    smoke: bool,
    smoke_max_real: int,
    smoke_max_pretrain: int,
    channel_start: int,
    channel_stop: int,
    split_manifest_path: Path | None = None,
) -> ScenarioData:
    resolved = resolve_scenario(spec.scenario_name, registry=registry)
    real_bundle = load_export_bundle(resolved.finetuning_dataset.bundle_dir)
    channel_start, channel_stop = _validate_channel_window(
        available_channels=int(real_bundle.arrays["counts_log1p"].shape[1]),
        channel_start=channel_start,
        channel_stop=channel_stop,
    )
    if split_manifest_path is None:
        manifest_name = f"regression__{spec.scenario_name}__seed{seed}"
        manifest_path = write_train_val_test_manifest(
            type("DatasetLike", (), {"metadata_rows": real_bundle.metadata_rows})(),  # simple duck-typed view
            manifest_name=manifest_name,
            test_fraction=test_fraction,
            validation_fraction=validation_fraction,
            seed=seed,
        )
    else:
        manifest_path = Path(split_manifest_path)
    manifest = read_manifest(manifest_path)
    index_by_id = _sample_id_to_index(real_bundle)
    train_idx = np.asarray([index_by_id[sample_id] for sample_id in manifest["splits"]["train"]], dtype=np.int64)
    val_idx = np.asarray([index_by_id[sample_id] for sample_id in manifest["splits"]["validation"]], dtype=np.int64)
    test_idx = np.asarray([index_by_id[sample_id] for sample_id in manifest["splits"]["test"]], dtype=np.int64)
    if smoke:
        train_idx = train_idx[: max(8, smoke_max_real)]
        val_idx = val_idx[: max(4, min(smoke_max_real // 4, len(val_idx)))]
        test_idx = test_idx[: max(4, min(smoke_max_real // 4, len(test_idx)))]

    pretrain_bundle = load_export_bundle(resolved.pretraining_dataset.bundle_dir) if resolved.pretraining_dataset else None
    pretrain_idx = None
    if pretrain_bundle is not None:
        _validate_channel_window(
            available_channels=int(pretrain_bundle.arrays["counts_log1p"].shape[1]),
            channel_start=channel_start,
            channel_stop=channel_stop,
        )
        pretrain_idx = np.arange(len(pretrain_bundle.metadata_rows), dtype=np.int64)
        if smoke:
            pretrain_idx = pretrain_idx[:smoke_max_pretrain]

    mixed_bundle = load_export_bundle(resolved.mixed_training_dataset.bundle_dir) if resolved.mixed_training_dataset else None
    mixed_idx = None
    if mixed_bundle is not None:
        _validate_channel_window(
            available_channels=int(mixed_bundle.arrays["counts_log1p"].shape[1]),
            channel_start=channel_start,
            channel_stop=channel_stop,
        )
        mixed_idx = np.arange(len(mixed_bundle.metadata_rows), dtype=np.int64)
        if smoke:
            mixed_idx = mixed_idx[:smoke_max_pretrain]

    train_inputs = _build_feature_matrix(
        real_bundle,
        train_idx,
        feature_mode=spec.feature_mode,
        channel_start=channel_start,
        channel_stop=channel_stop,
    )
    train_targets = np.asarray(real_bundle.arrays["composition"][train_idx], dtype=np.float32)
    train_counts = _bundle_counts(real_bundle, train_idx, channel_start=channel_start, channel_stop=channel_stop)
    train_peak_regions = _bundle_peak_regions(real_bundle, train_idx, channel_start=channel_start, channel_stop=channel_stop)

    if mixed_bundle is not None and mixed_idx is not None and mixed_idx.size:
        train_inputs = np.concatenate(
            [
                train_inputs,
                _build_feature_matrix(
                    mixed_bundle,
                    mixed_idx,
                    feature_mode=spec.feature_mode,
                    channel_start=channel_start,
                    channel_stop=channel_stop,
                ),
            ],
            axis=0,
        )
        train_targets = np.concatenate(
            [train_targets, np.asarray(mixed_bundle.arrays["composition"][mixed_idx], dtype=np.float32)],
            axis=0,
        )
        train_counts = np.concatenate(
            [train_counts, _bundle_counts(mixed_bundle, mixed_idx, channel_start=channel_start, channel_stop=channel_stop)],
            axis=0,
        )
        train_peak_regions = np.concatenate(
            [
                train_peak_regions,
                _bundle_peak_regions(mixed_bundle, mixed_idx, channel_start=channel_start, channel_stop=channel_stop),
            ],
            axis=0,
        )

    return ScenarioData(
        scenario=resolved.scenario,
        split_manifest_path=manifest_path,
        real_bundle=real_bundle,
        channel_start=channel_start,
        channel_stop=channel_stop,
        channel_count=channel_stop - channel_start + 1,
        train_inputs=train_inputs,
        train_targets=train_targets,
        train_counts=train_counts,
        train_peak_regions=train_peak_regions,
        val_inputs=_build_feature_matrix(
            real_bundle,
            val_idx,
            feature_mode=spec.feature_mode,
            channel_start=channel_start,
            channel_stop=channel_stop,
        ),
        val_targets=np.asarray(real_bundle.arrays["composition"][val_idx], dtype=np.float32),
        val_counts=_bundle_counts(real_bundle, val_idx, channel_start=channel_start, channel_stop=channel_stop),
        val_peak_regions=_bundle_peak_regions(real_bundle, val_idx, channel_start=channel_start, channel_stop=channel_stop),
        test_inputs=_build_feature_matrix(
            real_bundle,
            test_idx,
            feature_mode=spec.feature_mode,
            channel_start=channel_start,
            channel_stop=channel_stop,
        ),
        test_targets=np.asarray(real_bundle.arrays["composition"][test_idx], dtype=np.float32),
        test_counts=_bundle_counts(real_bundle, test_idx, channel_start=channel_start, channel_stop=channel_stop),
        test_peak_regions=_bundle_peak_regions(real_bundle, test_idx, channel_start=channel_start, channel_stop=channel_stop),
        pretrain_inputs=None
        if pretrain_bundle is None or pretrain_idx is None
        else _build_feature_matrix(
            pretrain_bundle,
            pretrain_idx,
            feature_mode=spec.feature_mode,
            channel_start=channel_start,
            channel_stop=channel_stop,
        ),
        pretrain_targets=None if pretrain_bundle is None or pretrain_idx is None else np.asarray(pretrain_bundle.arrays["composition"][pretrain_idx], dtype=np.float32),
        pretrain_counts=None
        if pretrain_bundle is None or pretrain_idx is None
        else _bundle_counts(pretrain_bundle, pretrain_idx, channel_start=channel_start, channel_stop=channel_stop),
        pretrain_peak_regions=None
        if pretrain_bundle is None or pretrain_idx is None
        else _bundle_peak_regions(pretrain_bundle, pretrain_idx, channel_start=channel_start, channel_stop=channel_stop),
    )


def _classical_search_space(algorithm: str, trial: optuna.trial.Trial, *, has_pretrain: bool) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if algorithm == "ridge":
        params["alpha"] = trial.suggest_float("alpha", 1e-4, 10.0, log=True)
    elif algorithm == "random_forest":
        params["n_estimators"] = trial.suggest_int("n_estimators", 50, 300)
        params["max_depth"] = trial.suggest_categorical("max_depth", [None, 4, 6, 8, 12])
        params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 4)
        params["max_features"] = trial.suggest_float("max_features", 0.4, 1.0)
    elif algorithm == "svm":
        params["C"] = trial.suggest_float("C", 1e-2, 10.0, log=True)
        params["epsilon"] = trial.suggest_float("epsilon", 1e-3, 1.0, log=True)
        params["kernel"] = trial.suggest_categorical("kernel", ["rbf", "linear"])
        params["gamma"] = "scale" if params["kernel"] == "linear" else trial.suggest_float("gamma", 1e-4, 1e-1, log=True)
    elif algorithm == "xgboost":
        params["n_estimators"] = trial.suggest_int("n_estimators", 50, 300)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 8)
        params["learning_rate"] = trial.suggest_float("learning_rate", 1e-3, 3e-1, log=True)
        params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
        params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.6, 1.0)
        params["reg_lambda"] = trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)
    else:
        raise ValueError(f"Unsupported classical algorithm '{algorithm}'.")
    if has_pretrain:
        params["pretrain_weight"] = trial.suggest_float("pretrain_weight", 0.1, 1.0)
    return params


def _neural_search_space(algorithm: str, trial: optuna.trial.Trial) -> dict[str, Any]:
    params: dict[str, Any] = {
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
    }
    if algorithm == "mlp_regressor":
        params["hidden_dim"] = trial.suggest_categorical("hidden_dim", [128, 256, 512])
        params["depth"] = trial.suggest_int("depth", 2, 4)
    elif algorithm == "cnn_regressor":
        params["base_channels"] = trial.suggest_categorical("base_channels", [16, 32, 64])
        params["depth"] = trial.suggest_int("depth", 2, 4)
    elif algorithm == "transformer_regressor":
        params["patch_size"] = trial.suggest_categorical("patch_size", [32, 64, 128])
        params["embed_dim"] = trial.suggest_categorical("embed_dim", [64, 128, 192])
        params["num_heads"] = trial.suggest_categorical("num_heads", [4, 8])
        params["num_layers"] = trial.suggest_int("num_layers", 2, 4)
    else:
        raise ValueError(f"Unsupported neural algorithm '{algorithm}'.")
    return params


def _reconstructive_search_space(algorithm: str, trial: optuna.trial.Trial, *, metric_name: str) -> dict[str, Any]:
    params: dict[str, Any] = {
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
    }
    if algorithm in {"mlp_ae", "mlp_vae"}:
        params["reconstruction_weight"] = trial.suggest_float("reconstruction_weight", 0.05, 0.5)
        params["hidden_dim"] = trial.suggest_categorical("hidden_dim", [128, 256, 512])
        params["latent_dim"] = trial.suggest_categorical("latent_dim", [32, 64, 128])
        params["depth"] = trial.suggest_int("depth", 2, 4)
    elif algorithm in {"cnn_ae", "cnn_vae"}:
        params["reconstruction_weight"] = trial.suggest_float("reconstruction_weight", 0.05, 0.5)
        params["base_channels"] = trial.suggest_categorical("base_channels", [16, 32, 64])
        params["latent_dim"] = trial.suggest_categorical("latent_dim", [32, 64, 128])
        params["depth"] = trial.suggest_int("depth", 2, 4)
    elif algorithm in {"transformer_ae", "transformer_vae"}:
        params["reconstruction_weight"] = trial.suggest_float("reconstruction_weight", 0.05, 0.5)
        params["patch_size"] = trial.suggest_categorical("patch_size", [32, 64, 128])
        params["embed_dim"] = trial.suggest_categorical("embed_dim", [64, 128, 192])
        params["num_heads"] = trial.suggest_categorical("num_heads", [4, 8])
        params["num_layers"] = trial.suggest_int("num_layers", 2, 4)
        params["latent_dim"] = trial.suggest_categorical("latent_dim", [32, 64, 128])
    elif algorithm == "dual_head_split_latent":
        params["reconstruction_weight"] = trial.suggest_float("reconstruction_weight", 0.05, 0.5)
        params["cnn_channels"] = trial.suggest_categorical("cnn_channels", [16, 32, 64])
        params["embed_dim"] = trial.suggest_categorical("embed_dim", [64, 128, 192])
        params["num_heads"] = trial.suggest_categorical("num_heads", [4, 8])
        params["num_layers"] = trial.suggest_int("num_layers", 2, 4)
        params["latent_free_dim"] = trial.suggest_categorical("latent_free_dim", [32, 64, 128])
        params["latent_comp_dim"] = trial.suggest_categorical("latent_comp_dim", [8, 16, 32])
    elif _is_dual_head_split_latent_v2(algorithm):
        flags = _dual_head_split_latent_v2_flags(algorithm)
        params["reconstruction_weight"] = trial.suggest_float("reconstruction_weight", 5e-3, 0.1, log=True)
        params["dropout"] = trial.suggest_float("dropout", 0.0, 0.3)
        params["cnn_channels"] = trial.suggest_categorical("cnn_channels", [16, 32, 64])
        params["cnn_depth"] = trial.suggest_int("cnn_depth", 2, 4)
        params["patch_size"] = trial.suggest_categorical("patch_size", [32, 64, 128])
        params["embed_dim"] = trial.suggest_categorical("embed_dim", [64, 128, 192])
        params["num_heads"] = trial.suggest_categorical("num_heads", [4, 8])
        params["num_layers"] = trial.suggest_int("num_layers", 2, 4)
        params["latent_free_dim"] = trial.suggest_categorical("latent_free_dim", [32, 64, 128])
        params["latent_comp_dim"] = trial.suggest_categorical("latent_comp_dim", [8, 16, 32])
        params["decoder_hidden_dim"] = trial.suggest_categorical("decoder_hidden_dim", [128, 256, 384])
        params["decoder_depth"] = trial.suggest_int("decoder_depth", 2, 3)
        params["comp_head_hidden_dim"] = trial.suggest_categorical("comp_head_hidden_dim", [64, 128, 256])
        params["use_layer_norm"] = trial.suggest_categorical("use_layer_norm", [True, False])
        if flags["enable_independence"]:
            params["independence_weight"] = trial.suggest_float("independence_weight", 1e-4, 0.1, log=True)
        if flags["enable_peak_routing"]:
            params["peak_gate_strength"] = trial.suggest_float("peak_gate_strength", 0.5, 2.0)
            params["high_freq_kernel_size"] = trial.suggest_categorical("high_freq_kernel_size", [33, 65, 129])
    elif algorithm == "dual_head_constrained_additive":
        params["reconstruction_weight"] = trial.suggest_float("reconstruction_weight", 5e-3, 0.1, log=True)
        params["dropout"] = trial.suggest_float("dropout", 0.0, 0.3)
        params["cnn_channels"] = trial.suggest_categorical("cnn_channels", [16, 32, 64])
        params["cnn_depth"] = trial.suggest_int("cnn_depth", 2, 4)
        params["patch_size"] = trial.suggest_categorical("patch_size", [32, 64, 128])
        params["embed_dim"] = trial.suggest_categorical("embed_dim", [64, 128, 192])
        params["num_heads"] = trial.suggest_categorical("num_heads", [4, 8])
        params["num_layers"] = trial.suggest_int("num_layers", 2, 4)
        params["latent_free_dim"] = trial.suggest_categorical("latent_free_dim", [32, 64, 128])
        params["latent_comp_dim"] = trial.suggest_categorical("latent_comp_dim", [4, 8, 16, 32])
        params["decoder_hidden_dim"] = trial.suggest_categorical("decoder_hidden_dim", [128, 256, 384])
        params["decoder_depth"] = trial.suggest_int("decoder_depth", 2, 3)
        params["comp_head_hidden_dim"] = trial.suggest_categorical("comp_head_hidden_dim", [64, 128, 256])
        params["independence_weight"] = trial.suggest_float("independence_weight", 1e-4, 0.1, log=True)
        params["use_layer_norm"] = trial.suggest_categorical("use_layer_norm", [True, False])
    elif algorithm in {"dual_head_mlp_free_ae", "dual_head_mlp_free_vae"}:
        params["reconstruction_weight"] = trial.suggest_float("reconstruction_weight", 5e-3, 0.1, log=True)
        params["dropout"] = trial.suggest_float("dropout", 0.0, 0.3)
        params["free_hidden_dim"] = trial.suggest_categorical("free_hidden_dim", [128, 256, 512])
        params["free_depth"] = trial.suggest_int("free_depth", 2, 4)
        params["patch_size"] = trial.suggest_categorical("patch_size", [32, 64, 128])
        params["embed_dim"] = trial.suggest_categorical("embed_dim", [64, 128, 192])
        params["num_heads"] = trial.suggest_categorical("num_heads", [4, 8])
        params["num_layers"] = trial.suggest_int("num_layers", 2, 4)
        params["latent_free_dim"] = trial.suggest_categorical("latent_free_dim", [32, 64, 128])
        params["latent_comp_dim"] = trial.suggest_categorical("latent_comp_dim", [4, 8, 16, 32])
        params["decoder_hidden_dim"] = trial.suggest_categorical("decoder_hidden_dim", [128, 256, 384])
        params["decoder_depth"] = trial.suggest_int("decoder_depth", 2, 3)
        params["comp_head_hidden_dim"] = trial.suggest_categorical("comp_head_hidden_dim", [64, 128, 256])
        params["independence_weight"] = trial.suggest_float("independence_weight", 1e-4, 0.1, log=True)
        params["use_layer_norm"] = trial.suggest_categorical("use_layer_norm", [True, False])
    else:
        raise ValueError(f"Unsupported reconstructive algorithm '{algorithm}'.")
    if algorithm.endswith("vae"):
        params["beta_kl"] = trial.suggest_float("beta_kl", 1e-4, 1e-2, log=True)
    if metric_name in {"recon_peak_weighted_mse", "recon_background_mse"}:
        params["region_weight_scale"] = trial.suggest_float("region_weight_scale", 1.0, 4.0)
    return params


def _smoke_params(spec: StudySpec, *, has_pretrain: bool) -> dict[str, Any]:
    region_weight = {"region_weight_scale": 2.0} if spec.metric_name in {"recon_peak_weighted_mse", "recon_background_mse"} else {}
    pretrain_weight = {"pretrain_weight": 0.3} if has_pretrain and spec.algorithm in {"ridge", "random_forest", "svm", "xgboost"} else {}
    if spec.algorithm == "ridge":
        return {"alpha": 1.0, **pretrain_weight}
    if spec.algorithm == "random_forest":
        return {"n_estimators": 50, "max_depth": 4, "min_samples_leaf": 1, "max_features": 1.0, **pretrain_weight}
    if spec.algorithm == "svm":
        return {"C": 1.0, "epsilon": 0.1, "kernel": "rbf", "gamma": 0.01, **pretrain_weight}
    if spec.algorithm == "xgboost":
        return {"n_estimators": 50, "max_depth": 4, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, **pretrain_weight}
    if spec.algorithm == "mlp_regressor":
        return {"lr": 1e-3, "weight_decay": 1e-5, "batch_size": 8, "dropout": 0.1, "hidden_dim": 128, "depth": 2}
    if spec.algorithm == "cnn_regressor":
        return {"lr": 1e-3, "weight_decay": 1e-5, "batch_size": 8, "dropout": 0.1, "base_channels": 16, "depth": 2}
    if spec.algorithm == "transformer_regressor":
        return {"lr": 1e-3, "weight_decay": 1e-5, "batch_size": 8, "dropout": 0.1, "patch_size": 64, "embed_dim": 64, "num_heads": 4, "num_layers": 2}
    if spec.algorithm in {"mlp_ae", "mlp_vae"}:
        payload = {"lr": 1e-3, "weight_decay": 1e-5, "batch_size": 8, "reconstruction_weight": 0.1, "hidden_dim": 128, "latent_dim": 32, "depth": 2, **region_weight}
        if spec.algorithm.endswith("vae"):
            payload["beta_kl"] = 1e-3
        return payload
    if spec.algorithm in {"cnn_ae", "cnn_vae"}:
        payload = {"lr": 1e-3, "weight_decay": 1e-5, "batch_size": 8, "reconstruction_weight": 0.1, "base_channels": 16, "latent_dim": 32, "depth": 2, **region_weight}
        if spec.algorithm.endswith("vae"):
            payload["beta_kl"] = 1e-3
        return payload
    if spec.algorithm in {"transformer_ae", "transformer_vae"}:
        payload = {"lr": 1e-3, "weight_decay": 1e-5, "batch_size": 8, "reconstruction_weight": 0.1, "patch_size": 64, "embed_dim": 64, "num_heads": 4, "num_layers": 2, "latent_dim": 32, **region_weight}
        if spec.algorithm.endswith("vae"):
            payload["beta_kl"] = 1e-3
        return payload
    if spec.algorithm == "dual_head_split_latent":
        return {
            "lr": 1e-3,
            "weight_decay": 1e-5,
            "batch_size": 8,
            "reconstruction_weight": 0.1,
            "cnn_channels": 16,
            "embed_dim": 64,
            "num_heads": 4,
            "num_layers": 2,
            "latent_free_dim": 32,
            "latent_comp_dim": 8,
            **region_weight,
        }
    if _is_dual_head_split_latent_v2(spec.algorithm):
        payload = {
            "lr": 1e-3,
            "weight_decay": 1e-5,
            "batch_size": 8,
            "reconstruction_weight": 0.02,
            "dropout": 0.1,
            "cnn_channels": 16,
            "cnn_depth": 2,
            "patch_size": 64,
            "embed_dim": 64,
            "num_heads": 4,
            "num_layers": 2,
            "latent_free_dim": 32,
            "latent_comp_dim": 8,
            "decoder_hidden_dim": 128,
            "decoder_depth": 2,
            "comp_head_hidden_dim": 64,
            "use_layer_norm": True,
            **region_weight,
        }
        flags = _dual_head_split_latent_v2_flags(spec.algorithm)
        if flags["enable_independence"]:
            payload["independence_weight"] = 0.01
        if flags["enable_peak_routing"]:
            payload["peak_gate_strength"] = 1.0
            payload["high_freq_kernel_size"] = 65
        return payload
    if spec.algorithm == "dual_head_constrained_additive":
        return {
            "lr": 1e-3,
            "weight_decay": 1e-5,
            "batch_size": 8,
            "reconstruction_weight": 0.02,
            "dropout": 0.1,
            "cnn_channels": 16,
            "cnn_depth": 2,
            "patch_size": 64,
            "embed_dim": 64,
            "num_heads": 4,
            "num_layers": 2,
            "latent_free_dim": 32,
            "latent_comp_dim": 8,
            "decoder_hidden_dim": 128,
            "decoder_depth": 2,
            "comp_head_hidden_dim": 64,
            "independence_weight": 0.01,
            "use_layer_norm": True,
            **region_weight,
        }
    if spec.algorithm in {"dual_head_mlp_free_ae", "dual_head_mlp_free_vae"}:
        payload = {
            "lr": 1e-3,
            "weight_decay": 1e-5,
            "batch_size": 8,
            "reconstruction_weight": 0.02,
            "dropout": 0.1,
            "free_hidden_dim": 128,
            "free_depth": 2,
            "patch_size": 64,
            "embed_dim": 64,
            "num_heads": 4,
            "num_layers": 2,
            "latent_free_dim": 32,
            "latent_comp_dim": 8,
            "decoder_hidden_dim": 128,
            "decoder_depth": 2,
            "comp_head_hidden_dim": 64,
            "independence_weight": 0.01,
            "use_layer_norm": True,
            **region_weight,
        }
        if spec.algorithm.endswith("vae"):
            payload["beta_kl"] = 1e-3
        return payload
    raise ValueError(f"No smoke params defined for '{spec.algorithm}'.")


def _reconstruction_loss_torch(
    metric_name: str,
    x_pred: torch.Tensor,
    x_true: torch.Tensor,
    peak_regions: torch.Tensor,
    *,
    region_weight_scale: float,
) -> torch.Tensor:
    if metric_name == "recon_global_mse":
        return F.mse_loss(x_pred, x_true)
    if metric_name == "recon_peak_weighted_mse":
        weights = 1.0 + region_weight_scale * peak_regions
        return ((weights * (x_pred - x_true) ** 2).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)).mean()
    if metric_name == "recon_background_mse":
        background = 1.0 - peak_regions
        weights = 1.0 + region_weight_scale * background
        return ((weights * (x_pred - x_true) ** 2).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)).mean()
    if metric_name == "recon_huber":
        return F.smooth_l1_loss(x_pred, x_true)
    raise ValueError(f"Unsupported reconstruction metric '{metric_name}'.")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _save_trial_json(path: Path, payload: dict[str, Any]) -> None:
    write_json(path, {key: _jsonable(value) for key, value in payload.items()})


def _load_latest_metrics(study_dir: Path, trial_number: int) -> dict[str, Any]:
    metrics_path = study_dir / "trials" / f"trial_{trial_number:04d}" / "metrics.json"
    return read_manifest(metrics_path)


def _resolve_transformer_warmstart_checkpoint(spec: StudySpec, args: argparse.Namespace) -> Path | None:
    warmstart_root = getattr(args, "warmstart_studies_root", None)
    if warmstart_root is None:
        return None
    study_dir = Path(warmstart_root) / spec.scenario_name / "regression_only" / "transformer_regressor" / "composition_mse"
    summary_path = study_dir / "best_trial.json"
    if summary_path.exists():
        payload = read_manifest(summary_path)
        checkpoint_value = payload.get("metrics", {}).get("checkpoint_path")
        if checkpoint_value:
            checkpoint_path = Path(checkpoint_value)
            if checkpoint_path.is_absolute() and checkpoint_path.exists():
                return checkpoint_path
            candidate = PROJECT_ROOT / checkpoint_path
            if candidate.exists():
                return candidate
            candidate = summary_path.parent / checkpoint_path
            if candidate.exists():
                return candidate
    fallback = study_dir / "best_model.pt"
    if fallback.exists():
        return fallback
    return None


def _load_matching_state(module: nn.Module, state_dict: dict[str, torch.Tensor]) -> list[str]:
    current_state = module.state_dict()
    matched = {key: value for key, value in state_dict.items() if key in current_state and current_state[key].shape == value.shape}
    if matched:
        module.load_state_dict(matched, strict=False)
    return sorted(matched)


def _forward_reconstructive_model(
    model: nn.Module,
    counts: torch.Tensor,
    peak_regions: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if getattr(model, "expects_peak_regions", False):
        return model(counts, peak_regions=peak_regions)
    return model(counts)


def _maybe_warmstart_reconstructive_model(
    model: nn.Module,
    spec: StudySpec,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if _is_dual_head_split_latent_v2(spec.algorithm):
        if not _dual_head_split_latent_v2_flags(spec.algorithm)["allow_warmstart"]:
            return None
    elif spec.algorithm not in {"dual_head_constrained_additive", "dual_head_mlp_free_ae", "dual_head_mlp_free_vae"}:
        return None
    checkpoint_path = _resolve_transformer_warmstart_checkpoint(spec, args)
    if checkpoint_path is None or not checkpoint_path.exists():
        return None

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state_dict, dict):
        return {"checkpoint_path": checkpoint_path, "status": "invalid_checkpoint"}

    encoder_keys = [key for key in state_dict if key != "head.weight" and key != "head.bias"]
    loaded_encoder_keys = _load_matching_state(model.comp_encoder, {key: state_dict[key] for key in encoder_keys})

    loaded_head_keys: list[str] = []
    head_weight = state_dict.get("head.weight")
    head_bias = state_dict.get("head.bias")
    target_head = getattr(model, "comp_direct_head", None)
    if target_head is not None and head_weight is not None and target_head.weight.shape == head_weight.shape:
        with torch.no_grad():
            target_head.weight.copy_(head_weight)
        loaded_head_keys.append("weight")
    if target_head is not None and head_bias is not None and target_head.bias.shape == head_bias.shape:
        with torch.no_grad():
            target_head.bias.copy_(head_bias)
        loaded_head_keys.append("bias")

    return {
        "checkpoint_path": checkpoint_path,
        "status": "loaded" if loaded_encoder_keys or loaded_head_keys else "shape_mismatch",
        "encoder_keys_loaded": loaded_encoder_keys,
        "head_keys_loaded": loaded_head_keys,
        "source_params": checkpoint.get("params", {}),
    }


def _synchronize_best_artifacts(spec: StudySpec, study: optuna.Study) -> None:
    try:
        best_trial = study.best_trial
    except ValueError:
        return
    trial_dir = spec.study_dir / "trials" / f"trial_{best_trial.number:04d}"
    if not trial_dir.exists():
        return
    for candidate_name in ["best_model.pt", "best_model.pkl"]:
        src = trial_dir / candidate_name
        if src.exists():
            dst = spec.study_dir / candidate_name
            shutil.copy2(src, dst)
    summary_path = spec.study_dir / "best_trial.json"
    metrics = _load_latest_metrics(spec.study_dir, best_trial.number)
    _save_trial_json(
        summary_path,
        {
            "study_name": spec.study_name,
            "algorithm": spec.algorithm,
            "regression_type": spec.regression_type,
            "scenario": spec.scenario_name,
            "metric_name": spec.metric_name,
            "trial_number": best_trial.number,
            "objective": study.best_value,
            "params": dict(best_trial.params),
            "metrics": metrics,
        },
    )


def _write_trials_summary(spec: StudySpec, study: optuna.Study) -> None:
    rows: list[dict[str, Any]] = []
    for trial in study.trials:
        rows.append(
            {
                "number": trial.number,
                "state": str(trial.state),
                "value": trial.value,
                "params": dict(trial.params),
                "user_attrs": dict(trial.user_attrs),
            }
        )
    _save_trial_json(spec.study_dir / "trials_summary.json", {"study_name": spec.study_name, "trials": rows})


def _create_study(spec: StudySpec, *, seed: int, args: argparse.Namespace) -> optuna.Study:
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=int(args.pruner_startup_trials),
        n_warmup_steps=int(args.pruner_warmup_steps),
        interval_steps=int(args.pruner_interval_steps),
        n_min_trials=int(args.pruner_min_trials),
    )
    return optuna.create_study(
        study_name=spec.study_name,
        storage=spec.storage_url,
        direction="minimize",
        load_if_exists=True,
        sampler=sampler,
        pruner=pruner,
    )


def _trial_target(args: argparse.Namespace) -> int:
    return int(args.target_total_trials) if args.target_total_trials is not None else int(args.n_trials)


def _count_target_trials(study: optuna.Study) -> int:
    target_states = {optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED}
    return sum(1 for trial in study.trials if trial.state in target_states)


def _standardize_features(train_x: np.ndarray, *other_arrays: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], dict[str, np.ndarray]]:
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std = np.where(std > 1e-6, std, 1.0)
    transformed = [(array - mean) / std for array in (train_x, *other_arrays)]
    return np.asarray(transformed[0], dtype=np.float32), [np.asarray(item, dtype=np.float32) for item in transformed[1:]], {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}


def _target_stats(y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = y_train.mean(axis=0, keepdims=True)
    std = y_train.std(axis=0, keepdims=True)
    std = np.where(std > 1e-6, std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def _make_loader(*arrays: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    tensors = [torch.as_tensor(array, dtype=torch.float32) for array in arrays]
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


def _evaluate_direct_torch(
    model: nn.Module,
    inputs: np.ndarray,
    targets: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    *,
    device: torch.device,
) -> tuple[float, dict[str, object], np.ndarray]:
    model.eval()
    with torch.no_grad():
        predictions = model(torch.as_tensor(inputs, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float32)
    pred_comp = predictions * target_std + target_mean
    metrics = summarize_composition_metrics(targets, pred_comp)
    return float(metrics["composition_mse"]), metrics, pred_comp


def _evaluate_reconstructive_torch(
    model: nn.Module,
    counts: np.ndarray,
    targets: np.ndarray,
    peak_regions: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    *,
    device: torch.device,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        output = _forward_reconstructive_model(
            model,
            torch.as_tensor(counts, dtype=torch.float32, device=device),
            peak_regions=torch.as_tensor(peak_regions, dtype=torch.float32, device=device),
        )
        pred_comp = output["composition"].cpu().numpy().astype(np.float32) * target_std + target_mean
        pred_recon = output["reconstruction"].cpu().numpy().astype(np.float32)
    comp_metrics = summarize_composition_metrics(targets, pred_comp)
    recon_metrics = summarize_reconstruction_metrics(counts, pred_recon, peak_regions)
    merged = dict(comp_metrics)
    merged.update(recon_metrics)
    return merged, pred_comp, pred_recon


def _latent_independence_penalty(z_free: torch.Tensor, z_comp: torch.Tensor) -> torch.Tensor:
    if z_free.ndim != 2 or z_comp.ndim != 2 or z_free.size(0) < 2 or z_comp.size(0) < 2:
        return z_free.new_zeros(())
    z_free_centered = z_free - z_free.mean(dim=0, keepdim=True)
    z_comp_centered = z_comp - z_comp.mean(dim=0, keepdim=True)
    z_free_norm = z_free_centered / z_free_centered.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    z_comp_norm = z_comp_centered / z_comp_centered.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    cross_correlation = z_free_norm.transpose(0, 1) @ z_comp_norm / float(z_free.size(0))
    return cross_correlation.pow(2).mean()


def _train_classical_trial(
    spec: StudySpec,
    data: ScenarioData,
    trial: optuna.trial.Trial,
    *,
    seed: int,
    trial_dir: Path,
    args: argparse.Namespace,
) -> float:
    deadline = _trial_deadline(args)
    params = _classical_search_space(spec.algorithm, trial, has_pretrain=data.pretrain_inputs is not None)
    x_train = data.train_inputs
    y_train = data.train_targets
    sample_weight = None
    if data.pretrain_inputs is not None and data.pretrain_targets is not None:
        pretrain_weight = float(params.get("pretrain_weight", 0.3))
        x_train = np.concatenate([data.pretrain_inputs, x_train], axis=0)
        y_train = np.concatenate([data.pretrain_targets, y_train], axis=0)
        sample_weight = np.concatenate(
            [
                np.full(data.pretrain_inputs.shape[0], pretrain_weight, dtype=np.float64),
                np.ones(data.train_inputs.shape[0], dtype=np.float64),
            ],
            axis=0,
        )

    scaler_payload = None
    x_val = data.val_inputs
    x_test = data.test_inputs
    if spec.algorithm in {"ridge", "svm"}:
        x_train, [x_val, x_test], scaler_payload = _standardize_features(x_train, x_val, x_test)

    estimator = build_classical_estimator(spec.algorithm, params, seed=seed)
    _fit_estimator_with_timeout(
        estimator,
        x_train,
        y_train,
        sample_weight,
        time_limit_seconds=_remaining_time_seconds(deadline),
    )

    val_pred = np.asarray(estimator.predict(x_val), dtype=np.float32)
    test_pred = np.asarray(estimator.predict(x_test), dtype=np.float32)
    val_metrics = summarize_composition_metrics(data.val_targets, val_pred)
    test_metrics = summarize_composition_metrics(data.test_targets, test_pred)

    checkpoint_path = trial_dir / "best_model.pkl"
    with checkpoint_path.open("wb") as handle:
        pickle.dump(
            {
                "algorithm": spec.algorithm,
                "params": params,
                "estimator": estimator,
                "feature_mode": spec.feature_mode,
                "scenario_name": spec.scenario_name,
                "channel_start": data.channel_start,
                "channel_stop": data.channel_stop,
                "channel_count": data.channel_count,
                "scaler": scaler_payload,
            },
            handle,
        )

    _save_trial_json(
        trial_dir / "config.json",
        {
            "study_name": spec.study_name,
            "algorithm": spec.algorithm,
            "scenario_name": spec.scenario_name,
            "metric_name": spec.metric_name,
            "channel_start": data.channel_start,
            "channel_stop": data.channel_stop,
            "channel_count": data.channel_count,
            "params": params,
        },
    )
    _save_trial_json(
        trial_dir / "metrics.json",
        {
            "validation": val_metrics,
            "test": test_metrics,
            "checkpoint_path": checkpoint_path,
            "time_budget_minutes": None if args.smoke_only else float(args.max_trial_minutes),
        },
    )
    trial.set_user_attr("checkpoint_path", str(checkpoint_path))
    return float(val_metrics["composition_mse"])


def _train_direct_torch_trial(
    spec: StudySpec,
    data: ScenarioData,
    trial: optuna.trial.Trial,
    *,
    args: argparse.Namespace,
    trial_dir: Path,
) -> float:
    device = _device_from_arg(args.device)
    deadline = _trial_deadline(args)
    params = _neural_search_space(spec.algorithm, trial)
    train_x, [val_x, test_x], input_scaler = _standardize_features(data.train_inputs, data.val_inputs, data.test_inputs)
    pretrain_x = None
    if data.pretrain_inputs is not None:
        mean = input_scaler["mean"]
        std = input_scaler["std"]
        pretrain_x = np.asarray((data.pretrain_inputs - mean) / std, dtype=np.float32)

    target_mean, target_std = _target_stats(data.train_targets)
    train_y = (data.train_targets - target_mean) / target_std
    val_y = data.val_targets
    test_y = data.test_targets
    pretrain_y = (data.pretrain_targets - target_mean) / target_std if data.pretrain_targets is not None else None

    model = build_neural_regressor(spec.algorithm, input_dim=train_x.shape[1], target_dim=train_y.shape[1], params=params).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))

    if pretrain_x is not None and pretrain_y is not None and args.pretrain_epochs > 0:
        pre_loader = _make_loader(pretrain_x, pretrain_y, batch_size=int(params["batch_size"]), shuffle=True)
        pretrain_epochs_ran = 0
        for _ in range(args.pretrain_epochs if not args.smoke_only else 1):
            _raise_if_deadline_exceeded(deadline)
            model.train()
            for batch_x, batch_y in pre_loader:
                _raise_if_deadline_exceeded(deadline)
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
            pretrain_epochs_ran += 1
    else:
        pretrain_epochs_ran = 0

    train_loader = _make_loader(train_x, train_y, batch_size=int(params["batch_size"]), shuffle=True)
    best_state = None
    best_objective = float("inf")
    patience_left = args.patience
    history: list[dict[str, float]] = []
    finetune_epochs = 2 if args.smoke_only else args.finetune_epochs
    stopped_due_to_time_budget = False
    for epoch in range(finetune_epochs):
        if deadline is not None and time.monotonic() >= deadline:
            stopped_due_to_time_budget = True
            break
        model.train()
        losses = []
        for batch_x, batch_y in train_loader:
            if deadline is not None and time.monotonic() >= deadline:
                stopped_due_to_time_budget = True
                break
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        if stopped_due_to_time_budget:
            break
        val_objective, val_metrics, _ = _evaluate_direct_torch(model, val_x, val_y, target_mean, target_std, device=device)
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses) if losses else 0.0), "val_objective": val_objective})
        trial.report(val_objective, epoch)
        if _may_prune_epoch(epoch, min_finetune_epochs_before_prune=args.min_finetune_epochs_before_prune) and trial.should_prune():
            raise optuna.TrialPruned()
        if val_objective < best_objective:
            best_objective = val_objective
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_left = args.patience
        else:
            if _may_early_stop_epoch(
                epoch,
                min_finetune_epochs_before_early_stop=args.min_finetune_epochs_before_early_stop,
            ):
                patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is None:
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    val_objective, val_metrics, _ = _evaluate_direct_torch(model, val_x, val_y, target_mean, target_std, device=device)
    test_objective, test_metrics, _ = _evaluate_direct_torch(model, test_x, test_y, target_mean, target_std, device=device)

    checkpoint_path = trial_dir / "best_model.pt"
    torch.save(
        {
            "algorithm": spec.algorithm,
            "params": params,
            "model_state_dict": model.state_dict(),
            "input_scaler": input_scaler,
            "target_mean": target_mean,
            "target_std": target_std,
            "feature_mode": spec.feature_mode,
            "channel_start": data.channel_start,
            "channel_stop": data.channel_stop,
            "channel_count": data.channel_count,
        },
        checkpoint_path,
    )
    _save_trial_json(
        trial_dir / "config.json",
        {
            "study_name": spec.study_name,
            "algorithm": spec.algorithm,
            "channel_start": data.channel_start,
            "channel_stop": data.channel_stop,
            "channel_count": data.channel_count,
            "params": params,
        },
    )
    _save_trial_json(
        trial_dir / "metrics.json",
        {
            "history": history,
            "pretrain_epochs_ran": pretrain_epochs_ran,
            "finetune_epochs_ran": len(history),
            "stopped_due_to_time_budget": stopped_due_to_time_budget,
            "validation": val_metrics,
            "test": test_metrics,
            "checkpoint_path": checkpoint_path,
            "time_budget_minutes": None if args.smoke_only else float(args.max_trial_minutes),
        },
    )
    trial.set_user_attr("checkpoint_path", str(checkpoint_path))
    return float(val_objective)


def _train_reconstructive_torch_trial(
    spec: StudySpec,
    data: ScenarioData,
    trial: optuna.trial.Trial,
    *,
    args: argparse.Namespace,
    trial_dir: Path,
) -> float:
    device = _device_from_arg(args.device)
    deadline = _trial_deadline(args)
    params = _reconstructive_search_space(spec.algorithm, trial, metric_name=spec.metric_name)
    target_mean, target_std = _target_stats(data.train_targets)
    train_y = (data.train_targets - target_mean) / target_std
    pretrain_y = (data.pretrain_targets - target_mean) / target_std if data.pretrain_targets is not None else None
    model = build_reconstructive_model(spec.algorithm, input_dim=data.train_counts.shape[1], target_dim=train_y.shape[1], params=params).to(device)
    warmstart_info = _maybe_warmstart_reconstructive_model(model, spec, args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    region_weight_scale = float(params.get("region_weight_scale", args.peak_weight_scale))
    recon_weight = float(params["reconstruction_weight"])
    beta_kl = float(params.get("beta_kl", 0.0))
    independence_weight = float(params.get("independence_weight", 0.0))

    def batch_loss(output: dict[str, torch.Tensor], batch_counts: torch.Tensor, batch_targets: torch.Tensor, batch_peak_regions: torch.Tensor) -> torch.Tensor:
        comp_loss = F.mse_loss(output["composition"], batch_targets)
        recon_loss = _reconstruction_loss_torch(spec.metric_name, output["reconstruction"], batch_counts, batch_peak_regions, region_weight_scale=region_weight_scale)
        if getattr(model, "learn_task_uncertainty", False):
            loss = torch.exp(-model.log_comp_var) * comp_loss + model.log_comp_var
            loss = loss + torch.exp(-model.log_recon_var) * recon_loss + model.log_recon_var
        else:
            loss = comp_loss + recon_weight * recon_loss
        if "z_free" in output and "z_comp" in output and independence_weight > 0.0:
            loss = loss + independence_weight * _latent_independence_penalty(output["z_free"], output["z_comp"])
        if "mu" in output and "logvar" in output:
            mu = output["mu"]
            logvar = output["logvar"]
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            loss = loss + beta_kl * kl
        return loss

    if data.pretrain_counts is not None and pretrain_y is not None and data.pretrain_peak_regions is not None and args.pretrain_epochs > 0:
        pre_loader = _make_loader(data.pretrain_counts, pretrain_y, data.pretrain_peak_regions, batch_size=int(params["batch_size"]), shuffle=True)
        pretrain_epochs_ran = 0
        for _ in range(args.pretrain_epochs if not args.smoke_only else 1):
            _raise_if_deadline_exceeded(deadline)
            model.train()
            for batch_counts, batch_targets, batch_peak_regions in pre_loader:
                _raise_if_deadline_exceeded(deadline)
                batch_counts = batch_counts.to(device)
                batch_targets = batch_targets.to(device)
                batch_peak_regions = batch_peak_regions.to(device)
                optimizer.zero_grad(set_to_none=True)
                output = _forward_reconstructive_model(model, batch_counts, peak_regions=batch_peak_regions)
                loss = batch_loss(output, batch_counts, batch_targets, batch_peak_regions)
                loss.backward()
                optimizer.step()
            pretrain_epochs_ran += 1
    else:
        pretrain_epochs_ran = 0

    train_loader = _make_loader(data.train_counts, train_y, data.train_peak_regions, batch_size=int(params["batch_size"]), shuffle=True)
    best_state = None
    best_objective = float("inf")
    patience_left = args.patience
    history: list[dict[str, float]] = []
    finetune_epochs = 2 if args.smoke_only else args.finetune_epochs
    stopped_due_to_time_budget = False
    for epoch in range(finetune_epochs):
        if deadline is not None and time.monotonic() >= deadline:
            stopped_due_to_time_budget = True
            break
        model.train()
        losses = []
        for batch_counts, batch_targets, batch_peak_regions in train_loader:
            if deadline is not None and time.monotonic() >= deadline:
                stopped_due_to_time_budget = True
                break
            batch_counts = batch_counts.to(device)
            batch_targets = batch_targets.to(device)
            batch_peak_regions = batch_peak_regions.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = _forward_reconstructive_model(model, batch_counts, peak_regions=batch_peak_regions)
            loss = batch_loss(output, batch_counts, batch_targets, batch_peak_regions)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        if stopped_due_to_time_budget:
            break
        val_metrics, _, _ = _evaluate_reconstructive_torch(
            model,
            data.val_counts,
            data.val_targets,
            data.val_peak_regions,
            target_mean,
            target_std,
            device=device,
        )
        val_objective = float(val_metrics["composition_mse"]) + recon_weight * float(val_metrics[spec.metric_name])
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses) if losses else 0.0), "val_objective": val_objective})
        trial.report(val_objective, epoch)
        if _may_prune_epoch(epoch, min_finetune_epochs_before_prune=args.min_finetune_epochs_before_prune) and trial.should_prune():
            raise optuna.TrialPruned()
        if val_objective < best_objective:
            best_objective = val_objective
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_left = args.patience
        else:
            if _may_early_stop_epoch(
                epoch,
                min_finetune_epochs_before_early_stop=args.min_finetune_epochs_before_early_stop,
            ):
                patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is None:
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    val_metrics, _, _ = _evaluate_reconstructive_torch(model, data.val_counts, data.val_targets, data.val_peak_regions, target_mean, target_std, device=device)
    test_metrics, _, _ = _evaluate_reconstructive_torch(model, data.test_counts, data.test_targets, data.test_peak_regions, target_mean, target_std, device=device)
    val_objective = float(val_metrics["composition_mse"]) + recon_weight * float(val_metrics[spec.metric_name])

    checkpoint_path = trial_dir / "best_model.pt"
    torch.save(
        {
            "algorithm": spec.algorithm,
            "params": params,
            "model_state_dict": model.state_dict(),
            "target_mean": target_mean,
            "target_std": target_std,
            "metric_name": spec.metric_name,
            "channel_start": data.channel_start,
            "channel_stop": data.channel_stop,
            "channel_count": data.channel_count,
        },
        checkpoint_path,
    )
    _save_trial_json(
        trial_dir / "config.json",
        {
            "study_name": spec.study_name,
            "algorithm": spec.algorithm,
            "channel_start": data.channel_start,
            "channel_stop": data.channel_stop,
            "channel_count": data.channel_count,
            "params": params,
            "metric_name": spec.metric_name,
        },
    )
    _save_trial_json(
        trial_dir / "metrics.json",
        {
            "history": history,
            "pretrain_epochs_ran": pretrain_epochs_ran,
            "finetune_epochs_ran": len(history),
            "stopped_due_to_time_budget": stopped_due_to_time_budget,
            "warmstart": warmstart_info,
            "validation": val_metrics,
            "test": test_metrics,
            "checkpoint_path": checkpoint_path,
            "time_budget_minutes": None if args.smoke_only else float(args.max_trial_minutes),
        },
    )
    if warmstart_info is not None:
        trial.set_user_attr("warmstart", _jsonable(warmstart_info))
    trial.set_user_attr("checkpoint_path", str(checkpoint_path))
    return val_objective


def _objective_factory(spec: StudySpec, data: ScenarioData, args: argparse.Namespace):
    def objective(trial: optuna.trial.Trial) -> float:
        trial_dir = ensure_dir(spec.study_dir / "trials" / f"trial_{trial.number:04d}")
        try:
            if spec.algorithm in REGRESSION_ONLY_ALGORITHMS:
                if spec.algorithm in {"ridge", "random_forest", "svm", "xgboost"}:
                    return _train_classical_trial(spec, data, trial, seed=args.seed, trial_dir=trial_dir, args=args)
                return _train_direct_torch_trial(spec, data, trial, args=args, trial_dir=trial_dir)
            return _train_reconstructive_torch_trial(spec, data, trial, args=args, trial_dir=trial_dir)
        except TrialTimeBudgetExceeded as error:
            trial.set_user_attr("stop_reason", "time_budget_exceeded")
            raise optuna.TrialPruned(str(error)) from error

    return objective


def _run_smoke_for_spec(spec: StudySpec, data: ScenarioData, args: argparse.Namespace) -> None:
    smoke_path = spec.study_dir / "smoke_result.json"
    if smoke_path.exists():
        return
    fixed_trial = optuna.trial.FixedTrial(_smoke_params(spec, has_pretrain=data.pretrain_inputs is not None))
    smoke_args = argparse.Namespace(**{**vars(args), "smoke_only": True})
    smoke_dir = ensure_dir(spec.study_dir / "smoke_trial")
    if spec.algorithm in REGRESSION_ONLY_ALGORITHMS:
        if spec.algorithm in {"ridge", "random_forest", "svm", "xgboost"}:
            value = _train_classical_trial(spec, data, fixed_trial, seed=args.seed, trial_dir=smoke_dir, args=smoke_args)
        else:
            value = _train_direct_torch_trial(spec, data, fixed_trial, args=smoke_args, trial_dir=smoke_dir)
    else:
        value = _train_reconstructive_torch_trial(spec, data, fixed_trial, args=smoke_args, trial_dir=smoke_dir)
    _save_trial_json(
        smoke_path,
        {
            "study_name": spec.study_name,
            "objective": value,
            "params": _smoke_params(spec, has_pretrain=data.pretrain_inputs is not None),
        },
    )
def run_round_robin(specs: list[StudySpec], data_map: dict[str, ScenarioData], args: argparse.Namespace) -> None:
    studies = {spec.study_name: _create_study(spec, seed=args.seed, args=args) for spec in specs}
    trial_target = _trial_target(args)

    if args.smoke_first or args.smoke_only:
        for spec in specs:
            _run_smoke_for_spec(spec, data_map[spec.scenario_name], args)
        if args.smoke_only:
            return

    while True:
        counts = {spec.study_name: _count_target_trials(studies[spec.study_name]) for spec in specs}
        incomplete = [spec for spec in specs if counts[spec.study_name] < trial_target]
        if not incomplete:
            break
        min_count = min(counts[spec.study_name] for spec in incomplete)
        progressed = False
        for spec in specs:
            current = counts[spec.study_name]
            if current > min_count or current >= trial_target:
                continue
            study = studies[spec.study_name]
            objective = _objective_factory(spec, data_map[spec.scenario_name], args)
            study.optimize(objective, n_trials=1)
            _synchronize_best_artifacts(spec, study)
            _write_trials_summary(spec, study)
            progressed = True
        if not progressed:
            break


def main() -> None:
    args = parse_args()
    registry = DatasetRegistry()
    specs = build_study_specs(args, registry)
    data_map = {
        scenario_name: prepare_scenario_data(
            specs_for_scenario[0],
            registry,
            test_fraction=args.test_fraction,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            smoke=args.smoke_first or args.smoke_only,
            smoke_max_real=args.smoke_max_real,
            smoke_max_pretrain=args.smoke_max_pretrain,
            channel_start=args.channel_start,
            channel_stop=args.channel_stop,
        )
        for scenario_name, specs_for_scenario in _group_specs_by_scenario(specs).items()
    }
    for spec in specs:
        _save_trial_json(
            spec.study_dir / "study_config.json",
            {
                "study_name": spec.study_name,
                "scenario_name": spec.scenario_name,
                "algorithm": spec.algorithm,
                "regression_type": spec.regression_type,
                "metric_name": spec.metric_name,
                "feature_mode": spec.feature_mode,
                "version_label": args.version,
                "version_slug": args.version_slug,
                "n_trials": args.n_trials,
                "target_total_trials": args.target_total_trials,
                "effective_trial_target": _trial_target(args),
                "smoke_first": args.smoke_first,
                "smoke_only": args.smoke_only,
                "pruner_startup_trials": args.pruner_startup_trials,
                "pruner_warmup_steps": args.pruner_warmup_steps,
                "pruner_interval_steps": args.pruner_interval_steps,
                "pruner_min_trials": args.pruner_min_trials,
                "min_finetune_epochs_before_prune": args.min_finetune_epochs_before_prune,
                "min_finetune_epochs_before_early_stop": args.min_finetune_epochs_before_early_stop,
                "channel_start": data_map[spec.scenario_name].channel_start,
                "channel_stop": data_map[spec.scenario_name].channel_stop,
                "channel_count": data_map[spec.scenario_name].channel_count,
                "split_manifest_path": data_map[spec.scenario_name].split_manifest_path,
            },
        )
    run_round_robin(specs, data_map, args)
    print(f"Completed regression round-robin studies under {args.studies_root}")


def _group_specs_by_scenario(specs: list[StudySpec]) -> dict[str, list[StudySpec]]:
    grouped: dict[str, list[StudySpec]] = {}
    for spec in specs:
        grouped.setdefault(spec.scenario_name, []).append(spec)
    return grouped


if __name__ == "__main__":
    main()
