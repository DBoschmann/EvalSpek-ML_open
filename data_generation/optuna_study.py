#!/usr/bin/env python

from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import json
import logging
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import optuna
from optuna.distributions import CategoricalDistribution, FloatDistribution

from data_generation.data import available_input_scaling_modes
from data_generation.features import available_feature_sets, available_target_representations, is_classical_model_type
from data_generation.training import (
    DEFAULT_PAIR_DILL,
    DEFAULT_STUDIES_DIR,
    TrainingConfig,
    compact_delta_metrics_payload,
    config_to_dict,
    prune_detailed_delta_artifacts,
    save_json,
    train_delta_model,
)
from data_generation.models import available_model_types
from data_generation.visualization import write_run_visualizations, write_study_visualizations


DEFAULT_LOGS_DIR = Path("data/reports/logs")


class _TeeTextIO:
    def __init__(self, *streams: object):
        self.streams = streams
        primary = streams[0] if streams else None
        self.encoding = getattr(primary, "encoding", "utf-8")

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            flush = getattr(stream, "flush", None)
            if flush is not None:
                flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            flush = getattr(stream, "flush", None)
            if flush is not None:
                flush()

    def isatty(self) -> bool:
        return any(bool(getattr(stream, "isatty", lambda: False)()) for stream in self.streams)


@contextlib.contextmanager
def tee_console_output(log_path: Path) -> object:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stdout = sys.stdout
    stderr = sys.stderr
    with log_path.open("a", encoding="utf-8") as log_handle:
        stdout_tee = _TeeTextIO(stdout, log_handle)
        stderr_tee = _TeeTextIO(stderr, log_handle)
        sys.stdout = stdout_tee
        sys.stderr = stderr_tee
        optuna_logger = optuna.logging.get_logger("optuna")
        optuna_file_handler = logging.StreamHandler(log_handle)
        optuna_file_handler.setFormatter(logging.Formatter("[%(levelname).1s %(asctime)s] %(message)s"))
        optuna_logger.addHandler(optuna_file_handler)
        start_time = datetime.now(UTC).isoformat()
        print(f"[{start_time}] Starting {' '.join(sys.argv)}")
        try:
            yield
            finish_time = datetime.now(UTC).isoformat()
            print(f"[{finish_time}] Finished successfully")
        except Exception:
            error_time = datetime.now(UTC).isoformat()
            print(f"[{error_time}] Exiting with an exception", file=sys.stderr)
            raise
        finally:
            optuna_logger.removeHandler(optuna_file_handler)
            optuna_file_handler.close()
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = stdout
            sys.stderr = stderr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an Optuna study for sim_spectra -> delta_(sim,real) correction training."
    )
    parser.add_argument("--pair-dill", type=Path, default=DEFAULT_PAIR_DILL)
    parser.add_argument("--counts-length", type=int, default=2**14)
    parser.add_argument("--channel-start", type=int, default=100, help="Inclusive zero-based start channel.")
    parser.add_argument("--channel-stop", type=int, default=12800, help="Inclusive zero-based stop channel.")
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Optional pair cap for smoke mode only. Normal runs always use all available pairs.",
    )
    parser.add_argument("--study-name", type=str, default="sim_to_real_delta_optuna")
    parser.add_argument("--studies-root", type=Path, default=DEFAULT_STUDIES_DIR)
    parser.add_argument("--storage", type=str, default=None, help="Optuna storage URI. Defaults to sqlite in the study folder.")
    parser.add_argument("--log-file", type=Path, default=None, help="Optional plain-text log file. Overrides --logs-root.")
    parser.add_argument("--logs-root", type=Path, default=DEFAULT_LOGS_DIR, help="Directory for automatic timestamped log files.")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument(
        "--target-total-trials",
        type=int,
        default=None,
        help="Resume until the study reaches this total Optuna trial count instead of always adding --n-trials more.",
    )
    parser.add_argument(
        "--trials-per-architecture",
        type=int,
        default=None,
        help="When set without --fixed-model-type, enqueue this many trials for each architecture and ignore --n-trials.",
    )
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--loss-name", choices=["mse", "linf"], default="mse")
    parser.add_argument(
        "--fixed-model-type",
        choices=list(available_model_types()),
        default=None,
        help="Optional fixed correction architecture. When set, Optuna tunes only this model family.",
    )
    parser.add_argument("--conditioning-mode", choices=["none", "metadata", "composition", "metadata_composition"], default="none")
    parser.add_argument("--input-scaling-mode", choices=list(available_input_scaling_modes()), default="log1p")
    parser.add_argument("--feature-set", choices=list(available_feature_sets()), default=None)
    parser.add_argument("--target-representation", choices=list(available_target_representations()), default=None)
    parser.add_argument("--input-pca-components", type=int, default=32)
    parser.add_argument("--target-pca-components", type=int, default=16)
    parser.add_argument("--sg-window-length", type=int, default=11)
    parser.add_argument("--sg-polyorder", type=int, default=3)
    parser.add_argument("--pls-components", type=int, default=16)
    parser.add_argument("--svr-c", type=float, default=10.0)
    parser.add_argument("--svr-epsilon", type=float, default=0.01)
    parser.add_argument("--svr-kernel", choices=["linear", "rbf", "poly"], default="rbf")
    parser.add_argument("--svr-gamma", type=float, default=1e-3)
    parser.add_argument("--krr-alpha", type=float, default=1.0)
    parser.add_argument("--krr-kernel", choices=["linear", "rbf", "poly"], default="rbf")
    parser.add_argument("--krr-gamma", type=float, default=1e-3)
    parser.add_argument("--gbm-n-estimators", type=int, default=200)
    parser.add_argument("--gbm-learning-rate", type=float, default=0.05)
    parser.add_argument("--gbm-max-depth", type=int, default=3)
    parser.add_argument("--exclude-pair-id", action="append", default=[])
    parser.add_argument("--posthoc-alpha-mode", choices=["global", "none", "auto"], default="global")
    parser.add_argument("--diffusion-steps", type=int, default=32)
    parser.add_argument("--diffusion-beta-schedule", choices=["linear", "cosine"], default="cosine")
    parser.add_argument("--diffusion-target-scale-mode", choices=["none", "train_rms"], default="train_rms")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=20, help="Stop only after this many validation steps without improvement.")
    parser.add_argument("--test-eval-interval", type=int, default=10, help="Run a test-set evaluation every N epochs.")
    parser.add_argument("--smoothness-lambda", type=float, default=1e-4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--retrain-best",
        action="store_true",
        help="After optimization, retrain the best trial with checkpoint saving enabled.",
    )
    parser.add_argument(
        "--skip-visualizations",
        action="store_true",
        help="Skip per-trial and study-level diagnostic figures for lower disk usage.",
    )
    return parser.parse_args()


def study_storage_uri(cli_args: argparse.Namespace, study_dir: Path) -> str:
    if cli_args.storage:
        return cli_args.storage
    return f"sqlite:///{(study_dir / 'study.db').resolve()}"


def _sanitize_for_filename(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return sanitized or "optuna_study"


def default_log_path(*, study_name: str, logs_root: Path) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    safe_name = _sanitize_for_filename(study_name)
    return Path(logs_root) / f"{safe_name}_{timestamp}.log"


def unique_named_run_dir(root: Path, base_name: str) -> Path:
    candidate = root / base_name
    if not candidate.exists():
        return candidate
    suffix = 2
    while True:
        candidate = root / f"{base_name}_rerun{suffix}"
        if not candidate.exists():
            return candidate
        suffix += 1


def expected_search_space(*, fixed_model_type: str | None = None) -> dict[str, object]:
    space: dict[str, object] = {}
    if fixed_model_type is None or not is_classical_model_type(fixed_model_type):
        space.update(
            {
                "hidden_dim": CategoricalDistribution(choices=(128, 256, 384, 512)),
                "batch_size": CategoricalDistribution(choices=(4, 8, 16)),
                "epochs": CategoricalDistribution(choices=(60, 80, 100, 120)),
                "lr": FloatDistribution(1e-4, 3e-3, log=True),
                "weight_decay": FloatDistribution(1e-6, 1e-3, log=True),
            }
        )
    if fixed_model_type is None:
        space["model_type"] = CategoricalDistribution(choices=tuple(available_model_types()))
    if fixed_model_type in {None, "residual_autoencoder", "residual_vae", "gated_residual_autoencoder"}:
        space["latent_dim"] = CategoricalDistribution(choices=(32, 64, 128, 256))
    if fixed_model_type in {None, "residual_vae"}:
        space["beta_kl"] = FloatDistribution(1e-5, 1e-2, log=True)
    if fixed_model_type in {None, "conditional_diffusion_1d"}:
        space["diffusion_steps"] = CategoricalDistribution(choices=(16, 32, 64))
        space["diffusion_beta_schedule"] = CategoricalDistribution(choices=("cosine", "linear"))
        space["diffusion_target_scale_mode"] = CategoricalDistribution(choices=("train_rms", "none"))
    if fixed_model_type in {None, "pls_delta"}:
        space["pls_components"] = CategoricalDistribution(choices=(4, 8, 16, 24, 32))
    if fixed_model_type in {None, "svr_pca_delta", "krr_pca_delta", "gbm_pca_delta"}:
        space["input_pca_components"] = CategoricalDistribution(choices=(8, 16, 32, 48))
        space["target_pca_components"] = CategoricalDistribution(choices=(4, 8, 16, 24))
    if fixed_model_type in {None, "svr_pca_delta"}:
        space["svr_c"] = FloatDistribution(1e-1, 1e2, log=True)
        space["svr_epsilon"] = FloatDistribution(1e-3, 1e-1, log=True)
        space["svr_gamma"] = FloatDistribution(1e-5, 1e-2, log=True)
    if fixed_model_type in {None, "krr_pca_delta"}:
        space["krr_alpha"] = FloatDistribution(1e-3, 1e1, log=True)
        space["krr_gamma"] = FloatDistribution(1e-5, 1e-2, log=True)
    if fixed_model_type in {None, "gbm_pca_delta"}:
        space["gbm_n_estimators"] = CategoricalDistribution(choices=(100, 200, 300))
        space["gbm_learning_rate"] = FloatDistribution(1e-2, 2e-1, log=True)
        space["gbm_max_depth"] = CategoricalDistribution(choices=(2, 3, 4))
    return space


def _distribution_signature(distribution: object) -> tuple[object, ...]:
    if isinstance(distribution, CategoricalDistribution):
        return ("categorical", tuple(distribution.choices))
    if isinstance(distribution, FloatDistribution):
        return ("float", distribution.low, distribution.high, distribution.log, distribution.step)
    return (type(distribution).__name__, repr(distribution))


def validate_existing_study_compatibility(
    study: optuna.Study,
    *,
    study_name: str,
    storage: str,
    fixed_model_type: str | None,
) -> None:
    expected = expected_search_space(fixed_model_type=fixed_model_type)
    incompatible: list[str] = []
    for trial in study.trials:
        for param_name, distribution in trial.distributions.items():
            if param_name not in expected:
                continue
            if _distribution_signature(distribution) != _distribution_signature(expected[param_name]):
                incompatible.append(
                    f"{param_name}: existing={_distribution_signature(distribution)} current={_distribution_signature(expected[param_name])}"
                )
        if incompatible:
            break
    if incompatible:
        details = "; ".join(incompatible)
        raise ValueError(
            "Existing Optuna study is incompatible with the current search space. "
            f"Study '{study_name}' at '{storage}' was created with older parameter distributions. "
            f"Incompatible parameters: {details}. "
            "Use a new --study-name, or delete/rename the old study directory if you want to restart from scratch."
        )


def _study_config_comparison_keys(cli_args: argparse.Namespace) -> list[str]:
    keys = [
        "pair_dill",
        "counts_length",
        "channel_start",
        "channel_stop",
        "max_pairs",
        "loss_name",
        "fixed_model_type",
        "conditioning_mode",
        "input_scaling_mode",
        "feature_set",
        "target_representation",
        "posthoc_alpha_mode",
        "diffusion_steps",
        "val_fraction",
        "test_fraction",
        "patience",
        "test_eval_interval",
        "smoothness_lambda",
        "seed",
        "smoke",
        "trials_per_architecture",
        "excluded_pair_ids",
    ]

    if cli_args.feature_set == "fs2_sg_derivative":
        keys.extend(["sg_window_length", "sg_polyorder"])
    if cli_args.fixed_model_type in {None, "conditional_diffusion_1d"}:
        keys.extend(["diffusion_beta_schedule", "diffusion_target_scale_mode"])

    deduped: list[str] = []
    for key in keys:
        if key not in deduped:
            deduped.append(key)
    return deduped


def validate_existing_study_config(cli_args: argparse.Namespace, study_dir: Path) -> None:
    config_path = study_dir / "study_config.json"
    if not config_path.exists():
        return
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    expected_all = {
        "pair_dill": str(cli_args.pair_dill),
        "counts_length": int(cli_args.counts_length),
        "channel_start": int(cli_args.channel_start),
        "channel_stop": int(cli_args.channel_stop),
        "max_pairs": cli_args.max_pairs,
        "loss_name": str(cli_args.loss_name),
        "fixed_model_type": cli_args.fixed_model_type,
        "conditioning_mode": str(cli_args.conditioning_mode),
        "input_scaling_mode": str(cli_args.input_scaling_mode),
        "feature_set": cli_args.feature_set,
        "target_representation": cli_args.target_representation,
        "input_pca_components": cli_args.input_pca_components,
        "target_pca_components": cli_args.target_pca_components,
        "sg_window_length": cli_args.sg_window_length,
        "sg_polyorder": cli_args.sg_polyorder,
        "pls_components": cli_args.pls_components,
        "svr_c": cli_args.svr_c,
        "svr_epsilon": cli_args.svr_epsilon,
        "svr_kernel": cli_args.svr_kernel,
        "svr_gamma": cli_args.svr_gamma,
        "krr_alpha": cli_args.krr_alpha,
        "krr_kernel": cli_args.krr_kernel,
        "krr_gamma": cli_args.krr_gamma,
        "gbm_n_estimators": cli_args.gbm_n_estimators,
        "gbm_learning_rate": cli_args.gbm_learning_rate,
        "gbm_max_depth": cli_args.gbm_max_depth,
        "posthoc_alpha_mode": str(cli_args.posthoc_alpha_mode),
        "diffusion_steps": cli_args.diffusion_steps,
        "diffusion_beta_schedule": str(cli_args.diffusion_beta_schedule),
        "diffusion_target_scale_mode": str(cli_args.diffusion_target_scale_mode),
        "val_fraction": cli_args.val_fraction,
        "test_fraction": cli_args.test_fraction,
        "patience": cli_args.patience,
        "test_eval_interval": cli_args.test_eval_interval,
        "smoothness_lambda": cli_args.smoothness_lambda,
        "seed": cli_args.seed,
        "smoke": cli_args.smoke,
        "trials_per_architecture": cli_args.trials_per_architecture,
        "excluded_pair_ids": list(cli_args.exclude_pair_id),
    }
    expected = {
        key: expected_all[key]
        for key in _study_config_comparison_keys(cli_args)
    }
    mismatches = [
        f"{key}: existing={payload.get(key)!r} current={value!r}"
        for key, value in expected.items()
        if payload.get(key) != value
    ]
    if mismatches:
        raise ValueError(
            "Existing study_config.json is incompatible with the requested run settings. "
            f"Use a new --study-name for the new data window or objective. Mismatches: {'; '.join(mismatches)}"
        )


def build_trial_config(cli_args: argparse.Namespace, trial: optuna.Trial, trial_run_dir: Path) -> TrainingConfig:
    model_type = cli_args.fixed_model_type or trial.suggest_categorical("model_type", list(available_model_types()))
    if is_classical_model_type(model_type):
        hidden_dim = 256
        batch_size = 8
        epochs = 1
        lr = 1e-3
        weight_decay = 1e-5
    else:
        hidden_dim = trial.suggest_categorical("hidden_dim", [128, 256, 384, 512])
        batch_size = trial.suggest_categorical("batch_size", [4, 8, 16])
        epochs = trial.suggest_categorical("epochs", [60, 80, 100, 120])
        lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

    latent_dim = 128
    beta_kl = 1e-3
    if model_type in {"residual_autoencoder", "residual_vae", "gated_residual_autoencoder"}:
        latent_dim = trial.suggest_categorical("latent_dim", [32, 64, 128, 256])
    if model_type == "residual_vae":
        beta_kl = trial.suggest_float("beta_kl", 1e-5, 1e-2, log=True)
    diffusion_steps = cli_args.diffusion_steps
    diffusion_beta_schedule = cli_args.diffusion_beta_schedule
    diffusion_target_scale_mode = cli_args.diffusion_target_scale_mode
    if model_type == "conditional_diffusion_1d":
        diffusion_steps = trial.suggest_categorical("diffusion_steps", [16, 32, 64])
        diffusion_beta_schedule = trial.suggest_categorical("diffusion_beta_schedule", ["cosine", "linear"])
        diffusion_target_scale_mode = trial.suggest_categorical("diffusion_target_scale_mode", ["train_rms", "none"])
    input_pca_components = cli_args.input_pca_components
    target_pca_components = cli_args.target_pca_components
    pls_components = cli_args.pls_components
    svr_c = cli_args.svr_c
    svr_epsilon = cli_args.svr_epsilon
    svr_gamma = cli_args.svr_gamma
    krr_alpha = cli_args.krr_alpha
    krr_gamma = cli_args.krr_gamma
    gbm_n_estimators = cli_args.gbm_n_estimators
    gbm_learning_rate = cli_args.gbm_learning_rate
    gbm_max_depth = cli_args.gbm_max_depth
    if model_type in {"svr_pca_delta", "krr_pca_delta", "gbm_pca_delta"}:
        input_pca_components = trial.suggest_categorical("input_pca_components", [8, 16, 32, 48])
        target_pca_components = trial.suggest_categorical("target_pca_components", [4, 8, 16, 24])
    if model_type == "pls_delta":
        pls_components = trial.suggest_categorical("pls_components", [4, 8, 16, 24, 32])
    if model_type == "svr_pca_delta":
        svr_c = trial.suggest_float("svr_c", 1e-1, 1e2, log=True)
        svr_epsilon = trial.suggest_float("svr_epsilon", 1e-3, 1e-1, log=True)
        svr_gamma = trial.suggest_float("svr_gamma", 1e-5, 1e-2, log=True)
    if model_type == "krr_pca_delta":
        krr_alpha = trial.suggest_float("krr_alpha", 1e-3, 1e1, log=True)
        krr_gamma = trial.suggest_float("krr_gamma", 1e-5, 1e-2, log=True)
    if model_type == "gbm_pca_delta":
        gbm_n_estimators = trial.suggest_categorical("gbm_n_estimators", [100, 200, 300])
        gbm_learning_rate = trial.suggest_float("gbm_learning_rate", 1e-2, 2e-1, log=True)
        gbm_max_depth = trial.suggest_categorical("gbm_max_depth", [2, 3, 4])

    config = TrainingConfig(
        pair_dill=cli_args.pair_dill,
        counts_length=cli_args.counts_length,
        channel_start=cli_args.channel_start,
        channel_stop=cli_args.channel_stop,
        max_pairs=cli_args.max_pairs,
        model_type=model_type,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        conditioning_mode=cli_args.conditioning_mode,
        input_scaling_mode=cli_args.input_scaling_mode,
        feature_set=cli_args.feature_set,
        target_representation=cli_args.target_representation,
        input_pca_components=input_pca_components,
        target_pca_components=target_pca_components,
        sg_window_length=cli_args.sg_window_length,
        sg_polyorder=cli_args.sg_polyorder,
        pls_components=pls_components,
        svr_c=svr_c,
        svr_epsilon=svr_epsilon,
        svr_kernel=cli_args.svr_kernel,
        svr_gamma=svr_gamma,
        krr_alpha=krr_alpha,
        krr_kernel=cli_args.krr_kernel,
        krr_gamma=krr_gamma,
        gbm_n_estimators=gbm_n_estimators,
        gbm_learning_rate=gbm_learning_rate,
        gbm_max_depth=gbm_max_depth,
        excluded_pair_ids=tuple(cli_args.exclude_pair_id),
        posthoc_alpha_mode=cli_args.posthoc_alpha_mode,
        beta_kl=beta_kl,
        diffusion_steps=diffusion_steps,
        diffusion_beta_schedule=diffusion_beta_schedule,
        diffusion_target_scale_mode=diffusion_target_scale_mode,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        loss_name=cli_args.loss_name,
        smoothness_lambda=cli_args.smoothness_lambda,
        val_fraction=cli_args.val_fraction,
        test_fraction=cli_args.test_fraction,
        seed=cli_args.seed,
        num_workers=cli_args.num_workers,
        patience=cli_args.patience,
        test_eval_interval=cli_args.test_eval_interval,
        run_name=trial_run_dir.name,
        output_root=trial_run_dir.parent,
        save_checkpoints=False,
        smoke=cli_args.smoke,
    )
    if cli_args.smoke:
        config.max_pairs = 24 if config.max_pairs is None else min(config.max_pairs, 24)
        config.batch_size = min(config.batch_size, 4)
        config.epochs = min(config.epochs, 2)
        config.hidden_dim = min(config.hidden_dim, 64)
        config.latent_dim = min(config.latent_dim, 32)
        config.patience = min(config.patience, 1)
    return config


def trial_payload(trial: optuna.trial.FrozenTrial) -> dict[str, object]:
    return {
        "number": trial.number,
        "state": trial.state.name,
        "value": trial.value,
        "params": trial.params,
        "user_attrs": trial.user_attrs,
    }


def architecture_trial_counts(study: optuna.Study) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for trial in study.trials:
        model_type = trial.params.get("model_type")
        if isinstance(model_type, str):
            counts[model_type] += 1
    return dict(counts)


def enqueue_balanced_architecture_trials(study: optuna.Study, *, trials_per_architecture: int) -> dict[str, int]:
    if trials_per_architecture <= 0:
        raise ValueError(f"trials_per_architecture must be positive, got {trials_per_architecture}.")
    model_types = list(available_model_types())
    counts = architecture_trial_counts(study)
    queued: dict[str, int] = {}
    for model_type in model_types:
        missing = max(0, int(trials_per_architecture) - int(counts.get(model_type, 0)))
        queued[model_type] = missing
        for _ in range(missing):
            study.enqueue_trial({"model_type": model_type})
    return queued


def model_family_summary_payload(study: optuna.Study, *, fixed_model_type: str | None = None) -> dict[str, object]:
    grouped: dict[str, list[optuna.trial.FrozenTrial]] = defaultdict(list)
    for trial in study.trials:
        if trial.state != optuna.trial.TrialState.COMPLETE:
            continue
        model_type = str(trial.params.get("model_type", fixed_model_type or "unknown"))
        grouped[model_type].append(trial)
    families: list[dict[str, object]] = []
    for model_type, trials in sorted(grouped.items(), key=lambda item: min(float(trial.value) for trial in item[1])):
        values = [float(trial.value) for trial in trials if trial.value is not None]
        best_trial = min(trials, key=lambda trial: float(trial.value))
        families.append(
            {
                "model_type": model_type,
                "n_trials": len(trials),
                "best_value": min(values),
                "mean_value": float(sum(values) / len(values)),
                "median_value": float(sorted(values)[len(values) // 2]) if len(values) % 2 == 1 else float(
                    0.5 * (sorted(values)[len(values) // 2 - 1] + sorted(values)[len(values) // 2])
                ),
                "best_trial_number": int(best_trial.number),
                "best_params": best_trial.params,
                "best_user_attrs": best_trial.user_attrs,
            }
        )
    return {"families": families}


def objective_metric_name(loss_name: str) -> str:
    return "corrected_linf" if loss_name == "linf" else "corrected_mse"


def count_target_trials(study: optuna.Study) -> int:
    target_states = {optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED}
    return sum(1 for trial in study.trials if trial.state in target_states)


def best_payload(study: optuna.Study) -> dict[str, object] | None:
    complete_trials = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not complete_trials:
        return None
    best_trial = study.best_trial
    return {
        "best_trial_number": best_trial.number,
        "best_value": best_trial.value,
        "best_params": best_trial.params,
        "best_user_attrs": best_trial.user_attrs,
    }


def retrain_best_trial(cli_args: argparse.Namespace, study: optuna.Study, study_dir: Path) -> Path | None:
    if not cli_args.retrain_best:
        return None
    if not any(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials):
        return None

    best = study.best_trial
    best_run_dir = unique_named_run_dir(study_dir, f"best_retrain_trial_{best.number:04d}")
    best_run_dir.mkdir(parents=True, exist_ok=False)
    retrain_config = TrainingConfig(
        pair_dill=cli_args.pair_dill,
        counts_length=cli_args.counts_length,
        channel_start=cli_args.channel_start,
        channel_stop=cli_args.channel_stop,
        max_pairs=cli_args.max_pairs,
        model_type=str(best.params.get("model_type", cli_args.fixed_model_type or "residual_autoencoder")),
        hidden_dim=int(best.params.get("hidden_dim", 256)),
        latent_dim=int(best.params.get("latent_dim", 128)),
        conditioning_mode=cli_args.conditioning_mode,
        input_scaling_mode=cli_args.input_scaling_mode,
        feature_set=cli_args.feature_set,
        target_representation=cli_args.target_representation,
        input_pca_components=int(best.params.get("input_pca_components", cli_args.input_pca_components)),
        target_pca_components=int(best.params.get("target_pca_components", cli_args.target_pca_components)),
        sg_window_length=cli_args.sg_window_length,
        sg_polyorder=cli_args.sg_polyorder,
        pls_components=int(best.params.get("pls_components", cli_args.pls_components)),
        svr_c=float(best.params.get("svr_c", cli_args.svr_c)),
        svr_epsilon=float(best.params.get("svr_epsilon", cli_args.svr_epsilon)),
        svr_kernel=cli_args.svr_kernel,
        svr_gamma=float(best.params.get("svr_gamma", cli_args.svr_gamma)),
        krr_alpha=float(best.params.get("krr_alpha", cli_args.krr_alpha)),
        krr_kernel=cli_args.krr_kernel,
        krr_gamma=float(best.params.get("krr_gamma", cli_args.krr_gamma)),
        gbm_n_estimators=int(best.params.get("gbm_n_estimators", cli_args.gbm_n_estimators)),
        gbm_learning_rate=float(best.params.get("gbm_learning_rate", cli_args.gbm_learning_rate)),
        gbm_max_depth=int(best.params.get("gbm_max_depth", cli_args.gbm_max_depth)),
        excluded_pair_ids=tuple(cli_args.exclude_pair_id),
        posthoc_alpha_mode=cli_args.posthoc_alpha_mode,
        beta_kl=float(best.params.get("beta_kl", 1e-3)),
        diffusion_steps=int(best.params.get("diffusion_steps", cli_args.diffusion_steps)),
        diffusion_beta_schedule=str(best.params.get("diffusion_beta_schedule", cli_args.diffusion_beta_schedule)),
        diffusion_target_scale_mode=str(
            best.params.get("diffusion_target_scale_mode", cli_args.diffusion_target_scale_mode)
        ),
        batch_size=int(best.params.get("batch_size", 8)),
        epochs=int(best.params.get("epochs", 80)),
        lr=float(best.params.get("lr", 1e-3)),
        weight_decay=float(best.params.get("weight_decay", 1e-5)),
        loss_name=cli_args.loss_name,
        smoothness_lambda=cli_args.smoothness_lambda,
        val_fraction=cli_args.val_fraction,
        test_fraction=cli_args.test_fraction,
        seed=cli_args.seed,
        num_workers=cli_args.num_workers,
        patience=cli_args.patience,
        test_eval_interval=cli_args.test_eval_interval,
        run_name=best_run_dir.name,
        output_root=best_run_dir.parent,
        save_checkpoints=True,
        smoke=cli_args.smoke,
    )
    artifacts = train_delta_model(retrain_config, run_dir=best_run_dir)
    if not cli_args.skip_visualizations:
        write_run_visualizations(artifacts)
    metrics_payload = artifacts.to_metrics_payload()
    if cli_args.skip_visualizations:
        metrics_payload = compact_delta_metrics_payload(metrics_payload)
        save_json(best_run_dir / "metrics.json", metrics_payload)
        removed = prune_detailed_delta_artifacts(best_run_dir)
        if removed:
            save_json(best_run_dir / "minimal_artifacts_cleanup.json", {"removed": removed})
    save_json(best_run_dir / "retrain_summary.json", metrics_payload)
    return best_run_dir


def main() -> None:
    cli_args = parse_args()
    if cli_args.max_pairs is not None and not cli_args.smoke:
        print("Ignoring --max-pairs; non-smoke Optuna runs always use all available pairs.")
        cli_args.max_pairs = None
    if cli_args.trials_per_architecture is not None and cli_args.fixed_model_type is not None:
        raise ValueError("--trials-per-architecture cannot be combined with --fixed-model-type.")
    if cli_args.trials_per_architecture is not None and cli_args.target_total_trials is not None:
        raise ValueError("--target-total-trials cannot be combined with --trials-per-architecture.")
    study_dir = cli_args.studies_root / cli_args.study_name
    trials_dir = study_dir / "trials"
    study_db_exists = (study_dir / "study.db").exists()
    study_dir.mkdir(parents=True, exist_ok=True)
    trials_dir.mkdir(parents=True, exist_ok=True)
    log_path = cli_args.log_file or default_log_path(study_name=cli_args.study_name, logs_root=cli_args.logs_root)
    with tee_console_output(log_path):
        validate_existing_study_config(cli_args, study_dir)

        storage = study_storage_uri(cli_args, study_dir)
        sampler = optuna.samplers.TPESampler(seed=None if study_db_exists else cli_args.seed)
        study = optuna.create_study(
            study_name=cli_args.study_name,
            storage=storage,
            direction="minimize",
            sampler=sampler,
            load_if_exists=True,
        )
        validate_existing_study_compatibility(
            study,
            study_name=cli_args.study_name,
            storage=storage,
            fixed_model_type=cli_args.fixed_model_type,
        )

        save_json(
            study_dir / "study_config.json",
            {
                "study_name": cli_args.study_name,
                "storage": storage,
                "log_file": str(log_path.resolve()),
                "n_trials": cli_args.n_trials,
                "target_total_trials": cli_args.target_total_trials,
                "trials_per_architecture": cli_args.trials_per_architecture,
                "timeout": cli_args.timeout,
                "seed": cli_args.seed,
                "pair_dill": str(cli_args.pair_dill),
                "counts_length": cli_args.counts_length,
                "channel_start": cli_args.channel_start,
                "channel_stop": cli_args.channel_stop,
                "channel_count": cli_args.channel_stop - cli_args.channel_start + 1,
                "max_pairs": cli_args.max_pairs,
                "loss_name": cli_args.loss_name,
                "fixed_model_type": cli_args.fixed_model_type,
                "conditioning_mode": cli_args.conditioning_mode,
                "input_scaling_mode": cli_args.input_scaling_mode,
                "feature_set": cli_args.feature_set,
                "target_representation": cli_args.target_representation,
                "input_pca_components": cli_args.input_pca_components,
                "target_pca_components": cli_args.target_pca_components,
                "sg_window_length": cli_args.sg_window_length,
                "sg_polyorder": cli_args.sg_polyorder,
                "posthoc_alpha_mode": cli_args.posthoc_alpha_mode,
                "excluded_pair_ids": list(cli_args.exclude_pair_id),
                "diffusion_steps": cli_args.diffusion_steps,
                "diffusion_beta_schedule": cli_args.diffusion_beta_schedule,
                "diffusion_target_scale_mode": cli_args.diffusion_target_scale_mode,
                "val_fraction": cli_args.val_fraction,
                "test_fraction": cli_args.test_fraction,
                "patience": cli_args.patience,
                "test_eval_interval": cli_args.test_eval_interval,
                "smoothness_lambda": cli_args.smoothness_lambda,
                "smoke": cli_args.smoke,
                "skip_visualizations": cli_args.skip_visualizations,
                "objective": f"validation {objective_metric_name(cli_args.loss_name)}",
            },
        )

        def objective(trial: optuna.Trial) -> float:
            trial_run_dir = trials_dir / f"trial_{trial.number:04d}"
            trial_run_dir.mkdir(parents=True, exist_ok=True)
            config = build_trial_config(cli_args, trial, trial_run_dir)
            save_json(trial_run_dir / "trial_config.json", config_to_dict(config))

            artifacts = train_delta_model(config, run_dir=trial_run_dir)
            if not cli_args.skip_visualizations:
                write_run_visualizations(artifacts)

            metrics_payload = artifacts.to_metrics_payload()
            if cli_args.skip_visualizations:
                metrics_payload = compact_delta_metrics_payload(metrics_payload)
                save_json(trial_run_dir / "metrics.json", metrics_payload)
                removed = prune_detailed_delta_artifacts(trial_run_dir)
                if removed:
                    save_json(trial_run_dir / "minimal_artifacts_cleanup.json", {"removed": removed})
            save_json(trial_run_dir / "trial_summary.json", metrics_payload)
            objective_metric = objective_metric_name(cli_args.loss_name)
            trial.set_user_attr("run_dir", str(trial_run_dir))
            trial.set_user_attr("best_epoch", artifacts.best_epoch)
            trial.set_user_attr("validation_corrected_mse", artifacts.validation.metrics["corrected_mse"])
            trial.set_user_attr("validation_uncorrected_mse", artifacts.validation.metrics["uncorrected_mse"])
            trial.set_user_attr("validation_corrected_median_mse", artifacts.validation.metrics["corrected_median_mse"])
            trial.set_user_attr("validation_uncorrected_median_mse", artifacts.validation.metrics["uncorrected_median_mse"])
            trial.set_user_attr("validation_corrected_linf", artifacts.validation.metrics["corrected_linf"])
            trial.set_user_attr("validation_uncorrected_linf", artifacts.validation.metrics["uncorrected_linf"])
            trial.set_user_attr("validation_mse_improvement", artifacts.validation.metrics["mse_improvement"])
            trial.set_user_attr("validation_linf_improvement", artifacts.validation.metrics["linf_improvement"])
            trial.set_user_attr("test_corrected_mse", artifacts.test.metrics["corrected_mse"])
            trial.set_user_attr("test_uncorrected_mse", artifacts.test.metrics["uncorrected_mse"])
            trial.set_user_attr("test_corrected_median_mse", artifacts.test.metrics["corrected_median_mse"])
            trial.set_user_attr("test_uncorrected_median_mse", artifacts.test.metrics["uncorrected_median_mse"])
            trial.set_user_attr("test_corrected_linf", artifacts.test.metrics["corrected_linf"])
            trial.set_user_attr("test_uncorrected_linf", artifacts.test.metrics["uncorrected_linf"])
            trial.set_user_attr("test_mse_improvement", artifacts.test.metrics["mse_improvement"])
            trial.set_user_attr("test_linf_improvement", artifacts.test.metrics["linf_improvement"])
            return float(artifacts.validation.metrics[objective_metric])

        scheduled_trials = cli_args.n_trials
        if cli_args.trials_per_architecture is not None:
            counts_before = architecture_trial_counts(study)
            queued_trials = enqueue_balanced_architecture_trials(
                study,
                trials_per_architecture=cli_args.trials_per_architecture,
            )
            scheduled_trials = sum(queued_trials.values())
            print(f"Balanced model search enabled: {cli_args.trials_per_architecture} trials per architecture.")
            for model_type in available_model_types():
                print(
                    f"Queued trials for {model_type}: {queued_trials.get(model_type, 0)} "
                    f"(existing={counts_before.get(model_type, 0)})"
                )
        elif cli_args.target_total_trials is not None:
            completed_trials = count_target_trials(study)
            scheduled_trials = max(0, int(cli_args.target_total_trials) - completed_trials)
            print(
                f"Resuming delta study to total_trials={cli_args.target_total_trials}. "
                f"counted={completed_trials} total_records={len(study.trials)} remaining={scheduled_trials}"
            )

        if scheduled_trials > 0:
            study.optimize(
                objective,
                n_trials=scheduled_trials,
                timeout=cli_args.timeout,
                catch=(RuntimeError, ValueError),
            )
        else:
            print("Delta study already reached the requested total trial count; skipping optimization.")

        trials_payload = [trial_payload(trial) for trial in study.trials]
        save_json(study_dir / "trials_summary.json", {"trials": trials_payload})
        save_json(
            study_dir / "model_family_summary.json",
            model_family_summary_payload(study, fixed_model_type=cli_args.fixed_model_type),
        )

        best = best_payload(study)
        if best is not None:
            save_json(study_dir / "best_trial.json", best)

        if not cli_args.skip_visualizations:
            write_study_visualizations(
                study_dir,
                trials_payload,
                objective_label=f"Validation {objective_metric_name(cli_args.loss_name)}",
            )
        retrain_dir = retrain_best_trial(cli_args, study, study_dir)

        print(f"Study directory: {study_dir}")
        print(f"Log file: {log_path.resolve()}")
        if best is None:
            print("No completed trials.")
            return
        print(f"Best trial: {best['best_trial_number']}")
        print(f"Best validation {objective_metric_name(cli_args.loss_name)}: {best['best_value']:.6f}")
        print(f"Best params: {best['best_params']}")
        best_test_median_mse = best["best_user_attrs"].get("test_corrected_median_mse")
        if isinstance(best_test_median_mse, (float, int)):
            print(f"Best test corrected median MSE: {float(best_test_median_mse):.6f}")
        if retrain_dir is not None:
            print(f"Retrained best trial into: {retrain_dir}")


if __name__ == "__main__":
    main()
