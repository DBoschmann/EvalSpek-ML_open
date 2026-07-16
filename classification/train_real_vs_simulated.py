from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.training import (
    DEFAULT_REAL_DILL,
    DEFAULT_RUNS_DIR,
    DEFAULT_SIMULATED_DILL,
    TrainingConfig,
    train_classifier,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a GADF/GASF/MTF image-based real-vs-simulated classifier from dill spectra caches."
    )
    parser.add_argument("--real-dill", type=Path, default=DEFAULT_REAL_DILL)
    parser.add_argument(
        "--simulated-dill",
        type=Path,
        nargs="+",
        default=[DEFAULT_SIMULATED_DILL],
        help="One or more simulated dill files. Default uses paired simulated-real spectra.",
    )
    parser.add_argument("--signal-mode", choices=["counts", "normalized", "log_normalized"], default="log_normalized")
    parser.add_argument(
        "--representation-mode",
        choices=["gadf_gasf_mtf", "gadf_only_repeated", "raw_signal_1d"],
        default="gadf_gasf_mtf",
    )
    parser.add_argument("--start-channel", type=int, default=120)
    parser.add_argument("--end-channel", type=int, default=12000)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--balance-mode", choices=["undersample", "none"], default="undersample")
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument(
        "--backbone",
        choices=["auto", "torchvision_resnet18", "custom_resnet18_like", "spectrum_cnn_1d"],
        default="auto",
        help="Classifier backbone. 'auto' prefers torchvision ResNet18 when available.",
    )
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--smoke", action="store_true", help="Use a tiny configuration for a quick end-to-end check.")
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    config = TrainingConfig(
        real_dill=cli_args.real_dill,
        simulated_dill=cli_args.simulated_dill,
        signal_mode=cli_args.signal_mode,
        representation_mode=cli_args.representation_mode,
        start_channel=cli_args.start_channel,
        end_channel=cli_args.end_channel,
        image_size=cli_args.image_size,
        balance_mode=cli_args.balance_mode,
        max_per_class=cli_args.max_per_class,
        batch_size=cli_args.batch_size,
        epochs=cli_args.epochs,
        lr=cli_args.lr,
        weight_decay=cli_args.weight_decay,
        val_fraction=cli_args.val_fraction,
        test_fraction=cli_args.test_fraction,
        seed=cli_args.seed,
        num_workers=cli_args.num_workers,
        base_channels=cli_args.base_channels,
        backbone=cli_args.backbone,
        patience=cli_args.patience,
        run_name=cli_args.run_name,
        output_root=cli_args.output_root,
        smoke=cli_args.smoke,
    )
    artifacts = train_classifier(config)
    print(f"Run directory: {artifacts.run_dir}")
    print(f"Validation accuracy: {artifacts.validation.metrics['accuracy']:.4f}")
    print(f"Test accuracy: {artifacts.test.metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
