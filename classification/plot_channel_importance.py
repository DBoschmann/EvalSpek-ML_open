from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.models import build_classifier
from classification.plot_cams import (
    _load_pyplot,
    _records_for_split,
    _select_examples,
    _split_indices,
    load_run_config,
    resolve_actual_backbone,
)
from classification.training import TrainingConfig, build_dataset_and_splits, save_json


os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

CHANNEL_NAMES = ["GADF", "GASF", "MTF"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot per-channel saliency and summed importance for the 3-channel time-series image stack."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--n-per-class", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-path", type=Path, default=None)
    return parser.parse_args()


def _default_output_path(run_dir: Path, split: str) -> Path:
    return run_dir / "figures" / f"{split}_channel_importance.png"


def _normalize_map(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    array = array - float(array.min())
    max_value = float(array.max())
    if max_value > 1e-8:
        array = array / max_value
    return np.clip(array, 0.0, 1.0)


def _background_rgb(values: np.ndarray) -> np.ndarray:
    normalized = _normalize_map(values)
    return np.repeat(normalized[..., None], 3, axis=2)


def _overlay(background: np.ndarray, intensity: np.ndarray) -> np.ndarray:
    plt = _load_pyplot()
    heatmap = plt.get_cmap("inferno")(_normalize_map(intensity))[..., :3].astype(np.float32)
    return np.clip(0.55 * background + 0.45 * heatmap, 0.0, 1.0)


def _interleave_examples(real_rows: list[dict[str, object]], simulated_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    ordered: list[dict[str, object]] = []
    max_len = max(len(real_rows), len(simulated_rows))
    for index in range(max_len):
        if index < len(real_rows):
            ordered.append(real_rows[index])
        if index < len(simulated_rows):
            ordered.append(simulated_rows[index])
    return ordered


def _device_from_arg(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def _channel_analysis(
    model: torch.nn.Module,
    image_np: np.ndarray,
    *,
    class_index: int,
    device: torch.device,
) -> dict[str, Any]:
    image = torch.as_tensor(image_np, dtype=torch.float32, device=device).unsqueeze(0)
    image.requires_grad_(True)

    model.zero_grad(set_to_none=True)
    logits = model(image)
    probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.float32)
    true_score = logits[:, class_index].sum()
    true_score.backward()

    gradients = image.grad.detach()[0]
    inputs = image.detach()[0]
    saliency = torch.abs(gradients * inputs).cpu().numpy().astype(np.float32)
    saliency_maps = np.stack([_normalize_map(saliency[channel_index]) for channel_index in range(saliency.shape[0])], axis=0)
    summed_saliency_map = _normalize_map(saliency_maps.sum(axis=0))

    saliency_scores = saliency.reshape(saliency.shape[0], -1).sum(axis=1).astype(np.float32)
    saliency_score_sum = float(saliency_scores.sum())
    if saliency_score_sum > 1e-8:
        saliency_fractions = (saliency_scores / saliency_score_sum).astype(np.float32)
    else:
        saliency_fractions = np.zeros_like(saliency_scores)

    baseline_true_score = float(logits[0, class_index].detach().cpu().item())
    positive_drops: list[float] = []
    with torch.no_grad():
        for channel_index in range(inputs.shape[0]):
            masked = image.detach().clone()
            masked[:, channel_index] = 0.0
            masked_logits = model(masked)
            masked_true_score = float(masked_logits[0, class_index].cpu().item())
            positive_drops.append(max(0.0, baseline_true_score - masked_true_score))
    ablation_drops = np.asarray(positive_drops, dtype=np.float32)
    ablation_drop_sum = float(ablation_drops.sum())
    if ablation_drop_sum > 1e-8:
        ablation_fractions = (ablation_drops / ablation_drop_sum).astype(np.float32)
    else:
        ablation_fractions = np.zeros_like(ablation_drops)

    return {
        "probabilities": probabilities,
        "saliency_maps": saliency_maps,
        "summed_saliency_map": summed_saliency_map,
        "saliency_scores": saliency_scores,
        "saliency_fractions": saliency_fractions,
        "ablation_drops": ablation_drops,
        "ablation_fractions": ablation_fractions,
    }


def main() -> None:
    cli_args = parse_args()
    run_dir = cli_args.run_dir
    checkpoint_path = cli_args.checkpoint or (run_dir / "best_model.pt")
    output_path = cli_args.output_path or _default_output_path(run_dir, cli_args.split)

    config: TrainingConfig = load_run_config(run_dir)
    dataset, train_indices, val_indices, test_indices = build_dataset_and_splits(config)
    split_indices = _split_indices(cli_args.split, train_indices, val_indices, test_indices)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actual_backbone = resolve_actual_backbone(config.backbone, checkpoint["model_state_dict"])
    device = _device_from_arg(cli_args.device)
    model = build_classifier(
        backbone=actual_backbone,
        in_channels=int(dataset.images.shape[1]),
        num_classes=2,
        base_channels=config.base_channels,
    ).float().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    records = _records_for_split(
        model,
        dataset.images,
        dataset.labels,
        dataset.metadata_rows,
        split_indices,
        device=device,
    )
    real_rows = _select_examples(records, label=0, n_examples=cli_args.n_per_class)
    simulated_rows = _select_examples(records, label=1, n_examples=cli_args.n_per_class)
    ordered_rows = _interleave_examples(real_rows, simulated_rows)
    if not ordered_rows:
        raise RuntimeError(f"No samples available for channel importance plotting in split '{cli_args.split}'.")

    plt = _load_pyplot()
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch

    n_rows = len(ordered_rows)
    fig, axes = plt.subplots(n_rows, 5, figsize=(22, max(4.5 * n_rows, 4.5)))
    if n_rows == 1:
        axes = np.asarray([axes])

    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "checkpoint_path": str(checkpoint_path),
        "actual_backbone": actual_backbone,
        "split": cli_args.split,
        "method": "gradient_x_input_with_channel_ablation_summary",
        "channel_names": CHANNEL_NAMES,
        "samples": [],
    }

    bar_legend_handles = [
        Patch(facecolor="#1f77b4", label="Saliency fraction"),
        Patch(facecolor="#ff7f0e", label="Ablation fraction"),
    ]

    for row_index, row in enumerate(ordered_rows):
        dataset_index = int(row["dataset_index"])
        label = int(row["label"])
        image_np = dataset.images[dataset_index]
        channel_stats = _channel_analysis(model, image_np, class_index=label, device=device)

        for channel_index, channel_name in enumerate(CHANNEL_NAMES):
            base = _background_rgb(image_np[channel_index])
            overlay = _overlay(base, channel_stats["saliency_maps"][channel_index])
            axis = axes[row_index, channel_index]
            axis.imshow(overlay)
            axis.axis("off")
            axis.set_title(
                f"{channel_name}\n"
                f"sal={float(channel_stats['saliency_fractions'][channel_index]):.2f}\n"
                f"abl={float(channel_stats['ablation_fractions'][channel_index]):.2f}"
            )

        combined_background = _background_rgb(np.mean(image_np, axis=0))
        summed_overlay = _overlay(combined_background, channel_stats["summed_saliency_map"])
        combined_axis = axes[row_index, 3]
        combined_axis.imshow(summed_overlay)
        combined_axis.axis("off")
        class_name = "Real" if label == 0 else "Improved Simulated"
        combined_axis.set_title(
            f"{class_name}\n"
            f"{row['sample_id']}\n"
            f"p(true)={float(row['true_class_probability']):.3f} pred={int(row['prediction'])}"
        )

        bar_axis = axes[row_index, 4]
        x_positions = np.arange(len(CHANNEL_NAMES), dtype=np.float32)
        width = 0.35
        bar_axis.bar(
            x_positions - width / 2.0,
            np.asarray(channel_stats["saliency_fractions"], dtype=np.float32),
            width=width,
            color="#1f77b4",
        )
        bar_axis.bar(
            x_positions + width / 2.0,
            np.asarray(channel_stats["ablation_fractions"], dtype=np.float32),
            width=width,
            color="#ff7f0e",
        )
        bar_axis.set_xticks(x_positions, CHANNEL_NAMES)
        bar_axis.set_ylim(0.0, 1.0)
        bar_axis.grid(axis="y", alpha=0.25)
        bar_axis.set_title("Channel Importance")
        if row_index == 0:
            bar_axis.legend(handles=bar_legend_handles, loc="upper right", fontsize=8)

        summary["samples"].append(
            {
                "sample_id": str(row["sample_id"]),
                "dataset_index": dataset_index,
                "label": label,
                "prediction": int(row["prediction"]),
                "true_class_probability": float(row["true_class_probability"]),
                "saliency_scores": [float(value) for value in np.asarray(channel_stats["saliency_scores"], dtype=np.float32)],
                "saliency_fractions": [float(value) for value in np.asarray(channel_stats["saliency_fractions"], dtype=np.float32)],
                "ablation_drops": [float(value) for value in np.asarray(channel_stats["ablation_drops"], dtype=np.float32)],
                "ablation_fractions": [float(value) for value in np.asarray(channel_stats["ablation_fractions"], dtype=np.float32)],
            }
        )

    mean_saliency = np.mean(
        np.asarray([sample["saliency_fractions"] for sample in summary["samples"]], dtype=np.float32),
        axis=0,
    )
    mean_ablation = np.mean(
        np.asarray([sample["ablation_fractions"] for sample in summary["samples"]], dtype=np.float32),
        axis=0,
    )
    summary["aggregate_mean_saliency_fractions"] = [float(value) for value in mean_saliency]
    summary["aggregate_mean_ablation_fractions"] = [float(value) for value in mean_ablation]

    color_mapper = plt.cm.ScalarMappable(cmap="inferno", norm=Normalize(vmin=0.0, vmax=1.0))
    color_mapper.set_array([])
    fig.subplots_adjust(left=0.10, right=0.98, top=0.88, wspace=0.25, hspace=0.42)
    colorbar_axis = fig.add_axes([0.035, 0.18, 0.015, 0.58])
    colorbar = fig.colorbar(color_mapper, cax=colorbar_axis)
    colorbar.ax.yaxis.set_ticks_position("left")
    colorbar.ax.yaxis.set_label_position("left")
    colorbar.set_label("Saliency intensity")
    fig.suptitle(
        f"Per-Channel Importance: GADF / GASF / MTF ({cli_args.split} split)",
        fontsize=14,
        y=0.985,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    summary_path = output_path.with_suffix(".json")
    save_json(summary_path, summary)
    print(f"Wrote channel-importance figure to {output_path}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
