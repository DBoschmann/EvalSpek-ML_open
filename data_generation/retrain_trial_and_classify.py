from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.training import (
    DEFAULT_REAL_DILL,
    DEFAULT_RUNS_DIR as DEFAULT_CLASSIFICATION_RUNS_DIR,
    TrainingConfig as ClassificationTrainingConfig,
    train_classifier,
)
from data_generation.apply_correction import apply_checkpoint_to_dills
from data_generation.training import (
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_RUNS_DIR,
    TrainingConfig,
    save_json,
    train_delta_model,
)
from data_generation.visualization import write_run_visualizations


DEFAULT_STUDY_DIR = Path("data_generation/studies/paired_delta_optuna_v3")
DEFAULT_SIMULATED_DILL = Path("data/dills/data_sim_root.dill")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Retrain one data_generation Optuna trial with checkpoints, apply it to a simulated dill, "
            "and train a classification real-vs-improved classifier."
        )
    )
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR)
    parser.add_argument("--trial-number", type=int, default=12)
    parser.add_argument("--real-dill", type=Path, default=DEFAULT_REAL_DILL)
    parser.add_argument("--simulated-dill", type=Path, default=DEFAULT_SIMULATED_DILL)
    parser.add_argument("--correction-runs-root", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--correction-output-root", type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument("--classification-output-root", type=Path, default=DEFAULT_CLASSIFICATION_RUNS_DIR)
    parser.add_argument("--start-channel", type=int, default=50)
    parser.add_argument("--end-channel", type=int, default=12500)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--signal-mode", choices=["counts", "normalized", "log_normalized"], default="log_normalized")
    parser.add_argument("--classification-backbone", choices=["auto", "torchvision_resnet18", "custom_resnet18_like"], default="auto")
    parser.add_argument("--classification-batch-size", type=int, default=16)
    parser.add_argument("--classification-epochs", type=int, default=20)
    parser.add_argument("--classification-lr", type=float, default=3e-4)
    parser.add_argument("--classification-weight-decay", type=float, default=1e-4)
    parser.add_argument("--classification-patience", type=int, default=5)
    parser.add_argument("--classification-balance-mode", choices=["undersample", "none"], default="undersample")
    parser.add_argument("--classification-max-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _trial_config_path(study_dir: Path, trial_number: int) -> Path:
    return study_dir / "trials" / f"trial_{trial_number:04d}" / "trial_config.json"


def _unique_run_name(output_root: Path, base_name: str) -> str:
    if not (output_root / base_name).exists():
        return base_name
    suffix = 2
    while (output_root / f"{base_name}_rerun{suffix}").exists():
        suffix += 1
    return f"{base_name}_rerun{suffix}"


def _latest_existing_checkpoint_run(output_root: Path, base_name: str) -> Path | None:
    candidates = sorted(
        output_root.glob(f"{base_name}*"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        if (candidate / "best_model.pt").exists():
            return candidate
    return None


def load_trial_training_config(
    study_dir: Path,
    trial_number: int,
    *,
    correction_runs_root: Path,
) -> TrainingConfig:
    trial_config_path = _trial_config_path(study_dir, trial_number)
    if not trial_config_path.exists():
        raise FileNotFoundError(f"Missing trial config: {trial_config_path}")
    payload = json.loads(trial_config_path.read_text(encoding="utf-8"))
    run_name = _unique_run_name(
        correction_runs_root,
        f"{study_dir.name}_trial_{trial_number:04d}_retrain",
    )
    return TrainingConfig(
        pair_dill=Path(str(payload["pair_dill"])),
        counts_length=int(payload["counts_length"]),
        channel_start=int(payload.get("channel_start", 0)),
        channel_stop=int(payload.get("channel_stop", int(payload["counts_length"]) - 1)),
        max_pairs=payload.get("max_pairs"),
        model_type=str(payload["model_type"]),
        hidden_dim=int(payload["hidden_dim"]),
        latent_dim=int(payload["latent_dim"]),
        conditioning_mode=str(payload.get("conditioning_mode", "none")),
        input_scaling_mode=str(payload.get("input_scaling_mode", "log1p")),
        feature_set=payload.get("feature_set"),
        target_representation=payload.get("target_representation"),
        input_pca_components=int(payload.get("input_pca_components", 32)),
        target_pca_components=int(payload.get("target_pca_components", 16)),
        sg_window_length=int(payload.get("sg_window_length", 11)),
        sg_polyorder=int(payload.get("sg_polyorder", 3)),
        pls_components=int(payload.get("pls_components", 16)),
        svr_c=float(payload.get("svr_c", 10.0)),
        svr_epsilon=float(payload.get("svr_epsilon", 0.01)),
        svr_kernel=str(payload.get("svr_kernel", "rbf")),
        svr_gamma=float(payload.get("svr_gamma", 1e-3)),
        krr_alpha=float(payload.get("krr_alpha", 1.0)),
        krr_kernel=str(payload.get("krr_kernel", "rbf")),
        krr_gamma=float(payload.get("krr_gamma", 1e-3)),
        gbm_n_estimators=int(payload.get("gbm_n_estimators", 200)),
        gbm_learning_rate=float(payload.get("gbm_learning_rate", 0.05)),
        gbm_max_depth=int(payload.get("gbm_max_depth", 3)),
        excluded_pair_ids=tuple(payload.get("excluded_pair_ids", [])),
        posthoc_alpha_mode=str(payload.get("posthoc_alpha_mode", "global")),
        beta_kl=float(payload.get("beta_kl", 1e-3)),
        diffusion_steps=int(payload.get("diffusion_steps", 32)),
        diffusion_beta_schedule=str(payload.get("diffusion_beta_schedule", "linear")),
        diffusion_target_scale_mode=str(payload.get("diffusion_target_scale_mode", "none")),
        batch_size=int(payload["batch_size"]),
        epochs=int(payload["epochs"]),
        lr=float(payload["lr"]),
        weight_decay=float(payload["weight_decay"]),
        loss_name=str(payload.get("loss_name", "mse")),
        smoothness_lambda=float(payload.get("smoothness_lambda", 0.0)),
        val_fraction=float(payload["val_fraction"]),
        test_fraction=float(payload["test_fraction"]),
        seed=int(payload.get("seed", 42)),
        num_workers=int(payload.get("num_workers", 0)),
        patience=int(payload.get("patience", 20)),
        test_eval_interval=int(payload.get("test_eval_interval", 10)),
        run_name=run_name,
        output_root=correction_runs_root,
        save_checkpoints=True,
        smoke=bool(payload.get("smoke", False)),
    )


def main() -> None:
    cli_args = parse_args()
    correction_run_prefix = f"{cli_args.study_dir.name}_trial_{cli_args.trial_number:04d}_retrain"
    reusable_run_dir = _latest_existing_checkpoint_run(
        cli_args.correction_runs_root,
        correction_run_prefix,
    )
    if reusable_run_dir is not None:
        checkpoint_path = reusable_run_dir / "best_model.pt"
        correction_run_dir = reusable_run_dir
    else:
        correction_config = load_trial_training_config(
            cli_args.study_dir,
            cli_args.trial_number,
            correction_runs_root=cli_args.correction_runs_root,
        )
        correction_artifacts = train_delta_model(correction_config)
        write_run_visualizations(correction_artifacts)
        if correction_artifacts.checkpoint_path is None:
            raise RuntimeError("Retrained correction run did not produce a checkpoint.")
        checkpoint_path = correction_artifacts.checkpoint_path
        correction_run_dir = correction_artifacts.run_dir

    correction_output_dir = cli_args.correction_output_root / correction_run_dir.name
    correction_summary = apply_checkpoint_to_dills(
        checkpoint_path,
        [cli_args.simulated_dill],
        output_dir=correction_output_dir,
        output_name_tag=f"trial_{cli_args.trial_number:04d}",
    )
    improved_dill = Path(str(correction_summary["outputs"][0]["output_dill"]))

    classification_run_name = (
        f"real_vs_improved_{correction_run_dir.name}_"
        f"ch{cli_args.start_channel}_{cli_args.end_channel}"
    )
    classification_run_name = _unique_run_name(
        cli_args.classification_output_root,
        classification_run_name,
    )
    classification_config = ClassificationTrainingConfig(
        real_dill=cli_args.real_dill,
        simulated_dill=[improved_dill],
        signal_mode=cli_args.signal_mode,
        start_channel=cli_args.start_channel,
        end_channel=cli_args.end_channel,
        image_size=cli_args.image_size,
        balance_mode=cli_args.classification_balance_mode,
        max_per_class=cli_args.classification_max_per_class,
        batch_size=cli_args.classification_batch_size,
        epochs=cli_args.classification_epochs,
        lr=cli_args.classification_lr,
        weight_decay=cli_args.classification_weight_decay,
        seed=cli_args.seed,
        backbone=cli_args.classification_backbone,
        patience=cli_args.classification_patience,
        run_name=classification_run_name,
        output_root=cli_args.classification_output_root,
    )
    classification_artifacts = train_classifier(classification_config)

    correction_metrics_path = correction_run_dir / "metrics.json"
    correction_metrics = {}
    if correction_metrics_path.exists():
        correction_metrics = json.loads(correction_metrics_path.read_text(encoding="utf-8"))
    summary = {
        "study_dir": str(cli_args.study_dir),
        "trial_number": cli_args.trial_number,
        "retrained_correction_run_dir": str(correction_run_dir),
        "retrained_checkpoint": str(checkpoint_path),
        "improved_dill": str(improved_dill),
        "classification_run_dir": str(classification_artifacts.run_dir),
        "classification_channels": {
            "start_channel": cli_args.start_channel,
            "end_channel": cli_args.end_channel,
        },
        "correction_validation_metrics": correction_metrics.get("validation", {}).get("metrics", {}),
        "correction_test_metrics": correction_metrics.get("test", {}).get("metrics", {}),
        "classification_validation_metrics": classification_artifacts.validation.metrics,
        "classification_test_metrics": classification_artifacts.test.metrics,
    }
    save_json(correction_run_dir / "trial_to_classification_summary.json", summary)
    save_json(classification_artifacts.run_dir / "upstream_correction_summary.json", summary)

    print(f"Retrained correction run: {correction_run_dir}")
    print(f"Improved dill: {improved_dill}")
    print(f"Classification run: {classification_artifacts.run_dir}")
    print(f"Classification validation accuracy: {classification_artifacts.validation.metrics['accuracy']:.4f}")
    print(f"Classification test accuracy: {classification_artifacts.test.metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
