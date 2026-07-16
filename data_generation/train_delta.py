from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.training import (
    DEFAULT_PAIR_DILL,
    DEFAULT_RUNS_DIR,
    TrainingConfig,
    train_delta_model,
)
from data_generation.data import available_input_scaling_modes
from data_generation.features import available_feature_sets, available_target_representations
from data_generation.models import available_model_types
from data_generation.visualization import write_run_visualizations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train sim_spectra -> delta_(sim,real) on paired real/simulated spectra."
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
    parser.add_argument("--model-type", choices=list(available_model_types()), default="split_background_peak")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=128)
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
    parser.add_argument("--beta-kl", type=float, default=1e-3)
    parser.add_argument("--diffusion-steps", type=int, default=32)
    parser.add_argument("--diffusion-beta-schedule", choices=["linear", "cosine"], default="cosine")
    parser.add_argument("--diffusion-target-scale-mode", choices=["none", "train_rms"], default="train_rms")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--loss-name", choices=["mse", "linf"], default="mse")
    parser.add_argument("--smoothness-lambda", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=20, help="Stop only after this many validation steps without improvement.")
    parser.add_argument("--test-eval-interval", type=int, default=10, help="Run a test-set evaluation every N epochs.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--skip-plots", action="store_true", help="Disable automatic figure generation for the run.")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    if cli_args.max_pairs is not None and not cli_args.smoke:
        print("Ignoring --max-pairs; non-smoke delta training runs always use all available pairs.")
        cli_args.max_pairs = None
    config = TrainingConfig(
        pair_dill=cli_args.pair_dill,
        counts_length=cli_args.counts_length,
        channel_start=cli_args.channel_start,
        channel_stop=cli_args.channel_stop,
        max_pairs=cli_args.max_pairs,
        model_type=cli_args.model_type,
        hidden_dim=cli_args.hidden_dim,
        latent_dim=cli_args.latent_dim,
        conditioning_mode=cli_args.conditioning_mode,
        input_scaling_mode=cli_args.input_scaling_mode,
        feature_set=cli_args.feature_set,
        target_representation=cli_args.target_representation,
        input_pca_components=cli_args.input_pca_components,
        target_pca_components=cli_args.target_pca_components,
        sg_window_length=cli_args.sg_window_length,
        sg_polyorder=cli_args.sg_polyorder,
        pls_components=cli_args.pls_components,
        svr_c=cli_args.svr_c,
        svr_epsilon=cli_args.svr_epsilon,
        svr_kernel=cli_args.svr_kernel,
        svr_gamma=cli_args.svr_gamma,
        krr_alpha=cli_args.krr_alpha,
        krr_kernel=cli_args.krr_kernel,
        krr_gamma=cli_args.krr_gamma,
        gbm_n_estimators=cli_args.gbm_n_estimators,
        gbm_learning_rate=cli_args.gbm_learning_rate,
        gbm_max_depth=cli_args.gbm_max_depth,
        excluded_pair_ids=tuple(cli_args.exclude_pair_id),
        posthoc_alpha_mode=cli_args.posthoc_alpha_mode,
        beta_kl=cli_args.beta_kl,
        diffusion_steps=cli_args.diffusion_steps,
        diffusion_beta_schedule=cli_args.diffusion_beta_schedule,
        diffusion_target_scale_mode=cli_args.diffusion_target_scale_mode,
        batch_size=cli_args.batch_size,
        epochs=cli_args.epochs,
        lr=cli_args.lr,
        weight_decay=cli_args.weight_decay,
        loss_name=cli_args.loss_name,
        smoothness_lambda=cli_args.smoothness_lambda,
        val_fraction=cli_args.val_fraction,
        test_fraction=cli_args.test_fraction,
        seed=cli_args.seed,
        num_workers=cli_args.num_workers,
        patience=cli_args.patience,
        test_eval_interval=cli_args.test_eval_interval,
        run_name=cli_args.run_name,
        output_root=cli_args.output_root,
        smoke=cli_args.smoke,
    )
    artifacts = train_delta_model(config)
    if not cli_args.skip_plots:
        write_run_visualizations(artifacts)
    print(f"Run directory: {artifacts.run_dir}")
    print(f"Validation corrected MSE: {artifacts.validation.metrics['corrected_mse']:.6f}")
    print(f"Validation corrected median MSE: {artifacts.validation.metrics['corrected_median_mse']:.6f}")
    print(f"Validation uncorrected MSE: {artifacts.validation.metrics['uncorrected_mse']:.6f}")
    print(f"Validation uncorrected median MSE: {artifacts.validation.metrics['uncorrected_median_mse']:.6f}")
    print(f"Validation corrected L_inf: {artifacts.validation.metrics['corrected_linf']:.6f}")
    print(f"Validation uncorrected L_inf: {artifacts.validation.metrics['uncorrected_linf']:.6f}")
    print(f"Test corrected MSE: {artifacts.test.metrics['corrected_mse']:.6f}")
    print(f"Test corrected median MSE: {artifacts.test.metrics['corrected_median_mse']:.6f}")
    print(f"Test uncorrected MSE: {artifacts.test.metrics['uncorrected_mse']:.6f}")
    print(f"Test uncorrected median MSE: {artifacts.test.metrics['uncorrected_median_mse']:.6f}")
    print(f"Test corrected L_inf: {artifacts.test.metrics['corrected_linf']:.6f}")
    print(f"Test uncorrected L_inf: {artifacts.test.metrics['uncorrected_linf']:.6f}")


if __name__ == "__main__":
    main()
