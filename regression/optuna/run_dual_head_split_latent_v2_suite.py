from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.utils.paths import REGRESSION_V2_CHECKPOINTS_DIR


V2_ALGORITHMS = (
    "dual_head_split_latent_v2_base",
    "dual_head_split_latent_v2_independence",
    "dual_head_split_latent_v2_warmstart",
    "dual_head_split_latent_v2_peak_routing",
    "dual_head_split_latent_v2_adaptive_weight",
)

DEFAULT_SCENARIOS = (
    "real_only",
    "simulated_pretrain_real_finetune",
    "improved_simulated_pretrain_real_finetune",
    "improved_simulated_mixed_real_train",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the dual-head split-latent v2 Optuna suite with the canonical regression study runner.")
    parser.add_argument(
        "--studies-root",
        type=Path,
        default=REGRESSION_V2_CHECKPOINTS_DIR / "studies_dual_head_split_latent_v2_suite",
        help="Destination study root for the v2 suite.",
    )
    parser.add_argument("--warmstart-studies-root", type=Path, default=REGRESSION_V2_CHECKPOINTS_DIR / "studies_full")
    parser.add_argument("--scenarios", nargs="*", default=list(DEFAULT_SCENARIOS))
    parser.add_argument("--reconstruction-metrics", nargs="*", default=None)
    parser.add_argument("--feature-mode", choices=["counts_only", "peak_only", "counts_peak_fused"], default="counts_only")
    parser.add_argument("--version", type=str, default=None)
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument("--target-total-trials", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrain-epochs", type=int, default=50)
    parser.add_argument("--finetune-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--max-trial-minutes", type=float, default=30.0)
    parser.add_argument("--min-finetune-epochs-before-prune", type=int, default=0)
    parser.add_argument("--min-finetune-epochs-before-early-stop", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resource-aware", dest="resource_aware", action="store_true")
    parser.add_argument("--no-resource-aware", dest="resource_aware", action="store_false")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--channel-start", type=int, default=100)
    parser.add_argument("--channel-stop", type=int, default=12800)
    parser.add_argument("--smoke-first", dest="smoke_first", action="store_true")
    parser.add_argument("--no-smoke-first", dest="smoke_first", action="store_false")
    parser.add_argument("--smoke-only", action="store_true", default=False)
    parser.add_argument("--smoke-max-real", type=int, default=64)
    parser.add_argument("--smoke-max-pretrain", type=int, default=128)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--system-ram-headroom-gb", type=float, default=8.0)
    parser.add_argument("--gpu-vram-headroom-gb", type=float, default=2.0)
    parser.add_argument("--max-cpu-workers", type=int, default=2)
    parser.add_argument("--max-gpu-workers-per-gpu", type=int, default=1)
    parser.add_argument("--classical-host-ram-gb", type=float, default=3.0)
    parser.add_argument("--direct-neural-host-ram-gb", type=float, default=6.0)
    parser.add_argument("--reconstructive-host-ram-gb", type=float, default=8.0)
    parser.add_argument("--cpu-torch-host-ram-gb", type=float, default=10.0)
    parser.add_argument("--direct-neural-gpu-vram-gb", type=float, default=4.0)
    parser.add_argument("--reconstructive-gpu-vram-gb", type=float, default=8.0)
    parser.add_argument("--compare-after", dest="compare_after", action="store_true")
    parser.add_argument("--no-compare-after", dest="compare_after", action="store_false")
    parser.add_argument(
        "--baseline-studies-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "full_pipeline_runs" / "1" / "regression_studies",
        help="Baseline study root passed to the comparison script.",
    )
    parser.set_defaults(smoke_first=True, compare_after=True, resource_aware=False)
    return parser.parse_args()


def _append_optional_arg(command: list[str], flag: str, value: object | None) -> None:
    if value is None:
        return
    command.extend([flag, str(value)])


def _run_command(command: list[str]) -> None:
    print("Running:")
    print(" ".join(shlex.quote(part) for part in command))
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def main() -> None:
    args = parse_args()

    study_command = [
        sys.executable,
        str(
            PROJECT_ROOT / "regression" / "optuna" / (
                "resource_aware_round_robin.py" if args.resource_aware else "round_robin_studies.py"
            )
        ),
        "--studies-root",
        str(args.studies_root),
        "--warmstart-studies-root",
        str(args.warmstart_studies_root),
        "--algorithms",
        *V2_ALGORITHMS,
        "--scenarios",
        *args.scenarios,
        "--feature-mode",
        args.feature_mode,
        "--n-trials",
        str(args.n_trials),
        "--seed",
        str(args.seed),
        "--pretrain-epochs",
        str(args.pretrain_epochs),
        "--finetune-epochs",
        str(args.finetune_epochs),
        "--patience",
        str(args.patience),
        "--max-trial-minutes",
        str(args.max_trial_minutes),
        "--min-finetune-epochs-before-prune",
        str(args.min_finetune_epochs_before_prune),
        "--min-finetune-epochs-before-early-stop",
        str(args.min_finetune_epochs_before_early_stop),
        "--test-fraction",
        str(args.test_fraction),
        "--validation-fraction",
        str(args.validation_fraction),
        "--channel-start",
        str(args.channel_start),
        "--channel-stop",
        str(args.channel_stop),
        "--smoke-max-real",
        str(args.smoke_max_real),
        "--smoke-max-pretrain",
        str(args.smoke_max_pretrain),
    ]
    if args.resource_aware:
        study_command.extend(
            [
                "--poll-seconds",
                str(args.poll_seconds),
                "--system-ram-headroom-gb",
                str(args.system_ram_headroom_gb),
                "--gpu-vram-headroom-gb",
                str(args.gpu_vram_headroom_gb),
                "--max-cpu-workers",
                str(args.max_cpu_workers),
                "--max-gpu-workers-per-gpu",
                str(args.max_gpu_workers_per_gpu),
                "--classical-host-ram-gb",
                str(args.classical_host_ram_gb),
                "--direct-neural-host-ram-gb",
                str(args.direct_neural_host_ram_gb),
                "--reconstructive-host-ram-gb",
                str(args.reconstructive_host_ram_gb),
                "--cpu-torch-host-ram-gb",
                str(args.cpu_torch_host_ram_gb),
                "--direct-neural-gpu-vram-gb",
                str(args.direct_neural_gpu_vram_gb),
                "--reconstructive-gpu-vram-gb",
                str(args.reconstructive_gpu_vram_gb),
            ]
        )
    else:
        study_command.extend(["--device", args.device])
    if args.version is not None:
        study_command.extend(["--version", args.version])
    if args.target_total_trials is not None:
        study_command.extend(["--target-total-trials", str(args.target_total_trials)])
    if args.reconstruction_metrics:
        study_command.extend(["--reconstruction-metrics", *args.reconstruction_metrics])
    if args.smoke_first:
        study_command.append("--smoke-first")
    else:
        study_command.append("--no-smoke-first")
    if args.smoke_only:
        study_command.append("--smoke-only")

    _run_command(study_command)

    if not args.compare_after:
        return

    compare_command = [
        sys.executable,
        str(PROJECT_ROOT / "regression" / "optuna" / "compare_dual_head_split_latent_v2_suite.py"),
        "--suite-studies-root",
        str(args.studies_root),
        "--baseline-studies-root",
        str(args.baseline_studies_root),
    ]
    _run_command(compare_command)


if __name__ == "__main__":
    main()
