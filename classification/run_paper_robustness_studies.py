from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.data import load_spectrum_collection, save_classification_data_dill
from classification.training import (
    TrainingConfig,
    build_dataset_and_splits,
    save_json,
    train_classifier,
    write_fixed_split_manifest,
)


DEFAULT_OUTPUT_DIR = Path("classification/studies/pipeline_probe_robustness")
DEFAULT_RAW_WINDOW_STARTS = (100, 3100, 6100, 9100)
RAW_WINDOW_WIDTH = 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run paper-facing classifier robustness studies: "
            "raw-window severity sweep, representation ablation, and repeated-seed stability reruns."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--raw-window-starts", type=int, nargs="+", default=list(DEFAULT_RAW_WINDOW_STARTS))
    parser.add_argument(
        "--selected-winners-csv",
        type=Path,
        default=Path("data/full_pipeline_runs/1/results/tables/selected_iteration_winners.csv"),
    )
    parser.add_argument("--raw-run-name", type=str, default="raw_vs_simulated_ch1000_2000_apr22")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def config_from_json(path: Path) -> TrainingConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return TrainingConfig(
        classification_dill=Path(str(payload["classification_dill"])) if payload.get("classification_dill") is not None else None,
        real_dill=Path(str(payload.get("real_dill", "data/dills/spectra_list.dill"))),
        simulated_dill=[Path(str(item)) for item in payload.get("simulated_dill", [])],
        signal_mode=str(payload.get("signal_mode", "log_normalized")),
        representation_mode=str(payload.get("representation_mode", "gadf_gasf_mtf")),
        start_channel=int(payload.get("start_channel", 120)),
        end_channel=int(payload.get("end_channel", 12000)),
        image_size=int(payload.get("image_size", 64)),
        balance_mode=str(payload.get("balance_mode", "undersample")),
        max_per_class=payload.get("max_per_class"),
        batch_size=int(payload.get("batch_size", 16)),
        epochs=int(payload.get("epochs", 20)),
        lr=float(payload.get("lr", 3e-4)),
        weight_decay=float(payload.get("weight_decay", 1e-4)),
        val_fraction=float(payload.get("val_fraction", 0.1)),
        test_fraction=float(payload.get("test_fraction", 0.2)),
        seed=int(payload.get("seed", 42)),
        num_workers=int(payload.get("num_workers", 0)),
        base_channels=int(payload.get("base_channels", 32)),
        backbone=str(payload.get("backbone", "auto")),
        patience=int(payload.get("patience", 5)),
        run_name=str(payload.get("run_name")) if payload.get("run_name") is not None else None,
        output_root=Path(str(payload.get("output_root", "classification/runs"))),
        fixed_split_manifest=Path(str(payload["fixed_split_manifest"])) if payload.get("fixed_split_manifest") is not None else None,
        smoke=bool(payload.get("smoke", False)),
        save_checkpoints=bool(payload.get("save_checkpoints", True)),
    ).normalized()


def ensure_manifest(config: TrainingConfig, manifest_path: Path, *, metadata: dict[str, object]) -> Path:
    if manifest_path.exists():
        return manifest_path
    base_config = replace(config, fixed_split_manifest=None, save_checkpoints=False)
    dataset, train_indices, val_indices, test_indices = build_dataset_and_splits(base_config)
    return write_fixed_split_manifest(
        manifest_path,
        dataset,
        train_indices,
        val_indices,
        test_indices,
        metadata=metadata,
    )


def run_or_load(config: TrainingConfig, run_dir: Path) -> dict[str, object]:
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    artifacts = train_classifier(config, run_dir=run_dir)
    payload = artifacts.to_metrics_payload()
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def summarize_group(rows: list[dict[str, object]], *, group_keys: list[str], metric_key: str) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[float]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in group_keys)].append(float(row[metric_key]))
    summary_rows: list[dict[str, object]] = []
    for group_key, values in sorted(grouped.items()):
        payload = {key: value for key, value in zip(group_keys, group_key)}
        payload["n_runs"] = len(values)
        payload["mean_accuracy"] = float(np.mean(values))
        payload["std_accuracy"] = float(np.std(values, ddof=0))
        payload["min_accuracy"] = float(np.min(values))
        payload["max_accuracy"] = float(np.max(values))
        summary_rows.append(payload)
    return summary_rows


def _resolve_repo_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _final_iteration_row(selected_winners_csv: Path) -> dict[str, str]:
    rows = read_csv(_resolve_repo_path(selected_winners_csv))
    return max(rows, key=lambda row: int(row["iteration"]))


def _final_best_trial_config(selected_winners_csv: Path) -> TrainingConfig:
    final_row = _final_iteration_row(selected_winners_csv)
    study_dir = _resolve_repo_path(final_row["classification_study_dir"])
    best_trial = json.loads((study_dir / "best_trial.json").read_text(encoding="utf-8"))
    run_dir = _resolve_repo_path(best_trial["best_user_attrs"]["run_dir"])
    config = config_from_json(run_dir / "config.json")
    if final_row.get("classification_fixed_split_manifest"):
        config.fixed_split_manifest = _resolve_repo_path(final_row["classification_fixed_split_manifest"])
    if config.classification_dill is not None:
        config.classification_dill = _resolve_repo_path(config.classification_dill)
    config.output_root = DEFAULT_OUTPUT_DIR
    return config.normalized()


def _raw_name_for_real_sample(sample_id: str) -> str:
    return f"{sample_id}sim"


def _build_matched_raw_reference_assets(args: argparse.Namespace, output_dir: Path) -> tuple[Path, Path]:
    base_config = _final_best_trial_config(args.selected_winners_csv)
    manifest_path = _resolve_repo_path(base_config.fixed_split_manifest)
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_payload = manifest_payload["splits"]

    real_spectra_by_name = {
        str(getattr(spectrum, "name", "")): spectrum
        for spectrum in load_spectrum_collection(_resolve_repo_path(base_config.real_dill))
    }
    raw_spectra_by_name = {
        str(getattr(spectrum, "name", "")): spectrum
        for spectrum in load_spectrum_collection(PROJECT_ROOT / "data/dills/data_sim_paired_real.dill")
    }

    selected_real_names: list[str] = []
    selected_raw_names: list[str] = []
    matched_manifest = {
        "format": "classification_fixed_split_manifest_v1",
        "dataset_size": 0,
        "class_counts": {"real": 0, "simulated": 0},
        "splits": {"train": [], "val": [], "test": []},
        "metadata": {
            "study": "matched_raw_reference",
            "source_manifest": str(manifest_path),
            "selected_winners_csv": str(_resolve_repo_path(args.selected_winners_csv)),
        },
    }

    for split_name in ("train", "val", "test"):
        real_rows = [row for row in split_payload[split_name] if int(row["label"]) == 0]
        for row in real_rows:
            real_name = str(row["sample_id"])
            raw_name = _raw_name_for_real_sample(real_name)
            if real_name not in real_spectra_by_name:
                raise KeyError(f"Missing real spectrum '{real_name}' while building matched raw reference.")
            if raw_name not in raw_spectra_by_name:
                raise KeyError(f"Missing raw simulated spectrum '{raw_name}' while building matched raw reference.")
            selected_real_names.append(real_name)
            selected_raw_names.append(raw_name)
            matched_manifest["splits"][split_name].append(
                {
                    "key": f"real::{real_name}::0",
                    "sample_id": real_name,
                    "source": "real",
                    "label": 0,
                }
            )
            matched_manifest["splits"][split_name].append(
                {
                    "key": f"simulated::{raw_name}::0",
                    "sample_id": raw_name,
                    "source": "simulated",
                    "label": 1,
                }
            )

    classification_dill = output_dir / "matched_raw_reference" / "classification_data.dill"
    matched_manifest_path = output_dir / "matched_raw_reference" / "fixed_split_manifest.json"
    if not classification_dill.exists():
        save_classification_data_dill(
            classification_dill,
            real_spectra=[real_spectra_by_name[name] for name in selected_real_names],
            simulated_spectra=[raw_spectra_by_name[name] for name in selected_raw_names],
            metadata={
                "source": "matched_raw_reference",
                "base_classification_manifest": str(manifest_path),
                "note": "Uses the same real sample IDs as the final improved-simulated study and the paired raw simulated counterparts.",
            },
        )

    matched_manifest["dataset_size"] = len(selected_real_names) + len(selected_raw_names)
    matched_manifest["class_counts"] = {"real": len(selected_real_names), "simulated": len(selected_raw_names)}
    save_json(matched_manifest_path, matched_manifest)
    return classification_dill, matched_manifest_path


def run_raw_window_sweep(args: argparse.Namespace, output_dir: Path) -> tuple[Path, Path]:
    raw_config = config_from_json(PROJECT_ROOT / "classification/runs" / args.raw_run_name / "config.json")
    raw_config.output_root = output_dir / "runs" / "raw_windows"
    raw_config.backbone = "custom_resnet18_like"
    raw_config.representation_mode = "gadf_gasf_mtf"
    manifest_path = output_dir / "raw_window_fixed_split.json"
    ensure_manifest(
        raw_config,
        manifest_path,
        metadata={"study": "raw_window_sweep", "window_width": RAW_WINDOW_WIDTH},
    )

    rows: list[dict[str, object]] = []
    for seed in args.seeds:
        for start_channel in args.raw_window_starts:
            end_channel = start_channel + RAW_WINDOW_WIDTH
            run_dir = output_dir / "runs" / "raw_windows" / f"seed_{seed}" / f"window_{start_channel}_{end_channel}"
            config = replace(
                raw_config,
                seed=seed,
                start_channel=start_channel,
                end_channel=end_channel,
                fixed_split_manifest=manifest_path,
                run_name=run_dir.name,
                save_checkpoints=False,
            )
            summary = run_or_load(config, run_dir)
            rows.append(
                {
                    "seed": seed,
                    "start_channel": start_channel,
                    "end_channel": end_channel,
                    "representation_mode": config.representation_mode,
                    "backbone": config.backbone,
                    "test_accuracy": float(summary["test"]["metrics"]["accuracy"]),
                    "validation_accuracy": float(summary["validation"]["metrics"]["accuracy"]),
                }
            )

    detail_path = output_dir / "raw_window_sweep.csv"
    summary_path = output_dir / "raw_window_sweep_summary.csv"
    write_csv(detail_path, rows, ["seed", "start_channel", "end_channel", "representation_mode", "backbone", "validation_accuracy", "test_accuracy"])
    write_csv(summary_path, summarize_group(rows, group_keys=["start_channel", "end_channel"], metric_key="test_accuracy"), ["start_channel", "end_channel", "n_runs", "mean_accuracy", "std_accuracy", "min_accuracy", "max_accuracy"])
    return detail_path, summary_path


def run_representation_ablation(args: argparse.Namespace, output_dir: Path) -> tuple[Path, Path]:
    base_config = _final_best_trial_config(args.selected_winners_csv)
    study_specs = [
        ("gadf_gasf_mtf", "custom_resnet18_like"),
        ("gadf_only_repeated", "custom_resnet18_like"),
        ("raw_signal_1d", "spectrum_cnn_1d"),
    ]
    rows: list[dict[str, object]] = []
    for seed in args.seeds:
        for representation_mode, backbone in study_specs:
            run_dir = output_dir / "runs" / "representation_ablation" / representation_mode / backbone / f"seed_{seed}"
            config = replace(
                base_config,
                seed=seed,
                representation_mode=representation_mode,
                backbone=backbone,
                run_name=run_dir.name,
                output_root=run_dir.parent,
                save_checkpoints=False,
            )
            summary = run_or_load(config, run_dir)
            rows.append(
                {
                    "seed": seed,
                    "representation_mode": representation_mode,
                    "backbone": backbone,
                    "validation_accuracy": float(summary["validation"]["metrics"]["accuracy"]),
                    "test_accuracy": float(summary["test"]["metrics"]["accuracy"]),
                }
            )

    detail_path = output_dir / "representation_ablation.csv"
    summary_path = output_dir / "representation_ablation_summary.csv"
    write_csv(detail_path, rows, ["seed", "representation_mode", "backbone", "validation_accuracy", "test_accuracy"])
    write_csv(summary_path, summarize_group(rows, group_keys=["representation_mode", "backbone"], metric_key="test_accuracy"), ["representation_mode", "backbone", "n_runs", "mean_accuracy", "std_accuracy", "min_accuracy", "max_accuracy"])
    return detail_path, summary_path


def run_seed_stability(args: argparse.Namespace, output_dir: Path) -> tuple[Path, Path]:
    common_probe_config = _final_best_trial_config(args.selected_winners_csv)
    common_probe_config = replace(
        common_probe_config,
        backbone="custom_resnet18_like",
        representation_mode="gadf_gasf_mtf",
    )
    rows: list[dict[str, object]] = []
    winners = read_csv(_resolve_repo_path(args.selected_winners_csv))
    for winner in winners:
        classification_dill = _resolve_repo_path(winner["classification_data_dill"])
        fixed_split_manifest = _resolve_repo_path(winner["classification_fixed_split_manifest"])
        for seed in args.seeds:
            rerun_dir = (
                output_dir
                / "runs"
                / "seed_stability"
                / f"iteration_{int(winner['iteration']):02d}_{winner['model_type']}"
                / f"seed_{seed}"
            )
            config = replace(
                common_probe_config,
                classification_dill=classification_dill,
                fixed_split_manifest=fixed_split_manifest,
                seed=seed,
                run_name=rerun_dir.name,
                output_root=rerun_dir.parent,
                save_checkpoints=False,
            )
            summary = run_or_load(config, rerun_dir)
            rows.append(
                {
                    "iteration": int(winner["iteration"]),
                    "model_type": winner["model_type"],
                    "seed": seed,
                    "validation_accuracy": float(summary["validation"]["metrics"]["accuracy"]),
                    "test_accuracy": float(summary["test"]["metrics"]["accuracy"]),
                    "original_selected_test_accuracy": float(winner["classification_best_test_accuracy"]),
                    "common_probe_backbone": config.backbone,
                    "common_representation_mode": config.representation_mode,
                }
            )

    summary_rows = summarize_group(rows, group_keys=["iteration", "model_type"], metric_key="test_accuracy")
    summary_rows.sort(key=lambda row: (float(row["mean_accuracy"]), int(row["iteration"])))
    for rank, row in enumerate(summary_rows, start=1):
        row["mean_rank_by_accuracy"] = rank

    detail_path = output_dir / "seed_stability.csv"
    summary_path = output_dir / "seed_stability_summary.csv"
    write_csv(detail_path, rows, ["iteration", "model_type", "seed", "common_probe_backbone", "common_representation_mode", "original_selected_test_accuracy", "validation_accuracy", "test_accuracy"])
    write_csv(summary_path, summary_rows, ["iteration", "model_type", "n_runs", "mean_accuracy", "std_accuracy", "min_accuracy", "max_accuracy", "mean_rank_by_accuracy"])
    return detail_path, summary_path


def run_matched_raw_reference(args: argparse.Namespace, output_dir: Path) -> tuple[Path, Path]:
    classification_dill, manifest_path = _build_matched_raw_reference_assets(args, output_dir)
    base_config = _final_best_trial_config(args.selected_winners_csv)
    base_config = replace(
        base_config,
        classification_dill=classification_dill,
        fixed_split_manifest=manifest_path,
        output_root=output_dir / "runs" / "matched_raw_reference",
        run_name=None,
        save_checkpoints=False,
    )

    study_specs = [("matched_final_config", int(base_config.start_channel), int(base_config.end_channel))]
    if (int(base_config.start_channel), int(base_config.end_channel)) != (100, 12801):
        study_specs.append(("matched_100_12800", 100, 12801))

    rows: list[dict[str, object]] = []
    for label, start_channel, end_channel in study_specs:
        run_dir = output_dir / "runs" / "matched_raw_reference" / label
        config = replace(
            base_config,
            start_channel=start_channel,
            end_channel=end_channel,
            run_name=run_dir.name,
            output_root=run_dir.parent,
        )
        summary = run_or_load(config, run_dir)
        rows.append(
            {
                "study_label": label,
                "seed": int(config.seed),
                "start_channel": int(start_channel),
                "end_channel_inclusive": int(end_channel) - 1,
                "representation_mode": config.representation_mode,
                "backbone": config.backbone,
                "image_size": int(config.image_size),
                "split_train": int(summary["split_summary"]["train"]),
                "split_val": int(summary["split_summary"]["val"]),
                "split_test": int(summary["split_summary"]["test"]),
                "validation_accuracy": float(summary["validation"]["metrics"]["accuracy"]),
                "test_accuracy": float(summary["test"]["metrics"]["accuracy"]),
            }
        )

    detail_path = output_dir / "matched_raw_reference.csv"
    summary_path = output_dir / "matched_raw_reference_summary.csv"
    write_csv(
        detail_path,
        rows,
        [
            "study_label",
            "seed",
            "start_channel",
            "end_channel_inclusive",
            "representation_mode",
            "backbone",
            "image_size",
            "split_train",
            "split_val",
            "split_test",
            "validation_accuracy",
            "test_accuracy",
        ],
    )
    write_csv(
        summary_path,
        rows,
        [
            "study_label",
            "seed",
            "start_channel",
            "end_channel_inclusive",
            "representation_mode",
            "backbone",
            "image_size",
            "split_train",
            "split_val",
            "split_test",
            "validation_accuracy",
            "test_accuracy",
        ],
    )
    return detail_path, summary_path


def main() -> None:
    args = parse_args()
    output_dir = _resolve_repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_detail, raw_summary = run_raw_window_sweep(args, output_dir)
    ablation_detail, ablation_summary = run_representation_ablation(args, output_dir)
    stability_detail, stability_summary = run_seed_stability(args, output_dir)
    matched_raw_detail, matched_raw_summary = run_matched_raw_reference(args, output_dir)

    manifest = {
        "output_dir": str(output_dir),
        "seeds": args.seeds,
        "raw_window_starts": args.raw_window_starts,
        "artifacts": {
            "raw_window_sweep": {"detail": str(raw_detail), "summary": str(raw_summary)},
            "representation_ablation": {"detail": str(ablation_detail), "summary": str(ablation_summary)},
            "seed_stability": {"detail": str(stability_detail), "summary": str(stability_summary)},
            "matched_raw_reference": {"detail": str(matched_raw_detail), "summary": str(matched_raw_summary)},
        },
    }
    save_json(output_dir / "study_manifest.json", manifest)
    print(raw_summary)
    print(ablation_summary)
    print(stability_summary)
    print(matched_raw_summary)


if __name__ == "__main__":
    main()
