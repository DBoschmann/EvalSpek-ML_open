from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.data import extract_signal, load_spectrum_collection
from classification.models import build_classifier
from classification.training import TrainingConfig, build_dataset_and_splits, save_json


os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"


def _load_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot Grad-CAM overlays for real and improved-simulated classification samples side by side."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument(
        "--selection-mode",
        choices=["paired", "showcase_three"],
        default="paired",
        help="Use the legacy paired layout or a 3-sample showcase layout.",
    )
    parser.add_argument("--n-pairs", type=int, default=4, help="Number of real/simulated examples to show.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-path", type=Path, default=None)
    return parser.parse_args()


def load_run_config(run_dir: Path) -> TrainingConfig:
    config_path = run_dir / "config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    config = TrainingConfig(
        real_dill=Path(str(payload["real_dill"])),
        simulated_dill=[Path(str(path)) for path in payload.get("simulated_dill", [])],
        signal_mode=str(payload.get("signal_mode", "log_normalized")),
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
        smoke=bool(payload.get("smoke", False)),
        save_checkpoints=bool(payload.get("save_checkpoints", True)),
    )
    return config.normalized()


def resolve_actual_backbone(config_backbone: str, state_dict: dict[str, torch.Tensor]) -> str:
    if config_backbone != "auto":
        return config_backbone
    keys = state_dict.keys()
    if any(key.startswith("model.conv1") or key.startswith("model.layer1") for key in keys):
        return "torchvision_resnet18"
    if any(key.startswith("stem.") or key.startswith("layer1.") for key in keys):
        return "custom_resnet18_like"
    return config_backbone


def target_layer_for_model(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "layer4"):
        return model.layer4[-1]  # type: ignore[index]
    wrapped = getattr(model, "model", None)
    if wrapped is not None and hasattr(wrapped, "layer4"):
        return wrapped.layer4[-1]  # type: ignore[index]
    raise ValueError("Could not resolve a target layer for CAM generation.")


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.forward_handle = target_layer.register_forward_hook(self._forward_hook)
        self.backward_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _backward_hook(
        self,
        module: torch.nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output[0] is None:
            self.gradients = None
        else:
            self.gradients = grad_output[0].detach()

    def compute(self, image: torch.Tensor, *, class_index: int) -> tuple[np.ndarray, np.ndarray]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        score = logits[:, class_index].sum()
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Missing activations or gradients for CAM computation.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
        cam_np -= float(cam_np.min())
        max_value = float(cam_np.max())
        if max_value > 1e-8:
            cam_np /= max_value
        return logits.detach().cpu().numpy()[0], cam_np

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()


def _normalized_rgb(image: np.ndarray) -> np.ndarray:
    rgb = np.transpose(image, (1, 2, 0)).astype(np.float32, copy=False)
    normalized = np.empty_like(rgb)
    for channel_index in range(rgb.shape[2]):
        channel = rgb[:, :, channel_index]
        channel_min = float(channel.min())
        channel_max = float(channel.max())
        if channel_max - channel_min > 1e-8:
            normalized[:, :, channel_index] = (channel - channel_min) / (channel_max - channel_min)
        else:
            normalized[:, :, channel_index] = 0.0
    return np.clip(normalized, 0.0, 1.0)


def _cam_overlay(image: np.ndarray, cam: np.ndarray) -> np.ndarray:
    plt = _load_pyplot()
    rgb = _normalized_rgb(image)
    heatmap = plt.get_cmap("inferno")(np.clip(cam, 0.0, 1.0))[..., :3].astype(np.float32)
    overlay = 0.55 * rgb + 0.45 * heatmap
    return np.clip(overlay, 0.0, 1.0)


def _split_indices(
    split_name: str,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    test_indices: np.ndarray,
) -> np.ndarray:
    if split_name == "train":
        return train_indices
    if split_name == "validation":
        return val_indices
    if split_name == "test":
        return test_indices
    raise ValueError(f"Unsupported split '{split_name}'.")


def _records_for_split(
    model: torch.nn.Module,
    images: np.ndarray,
    labels: np.ndarray,
    metadata_rows: list[dict[str, object]],
    split_indices: np.ndarray,
    *,
    device: torch.device,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    model.eval()
    with torch.no_grad():
        for dataset_index in split_indices.tolist():
            image = torch.as_tensor(images[dataset_index], dtype=torch.float32).unsqueeze(0).to(device)
            logits = model(image)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
            label = int(labels[dataset_index])
            prediction = int(np.argmax(probabilities))
            rows.append(
                {
                    "dataset_index": dataset_index,
                    "label": label,
                    "prediction": prediction,
                    "correct": prediction == label,
                    "true_class_probability": float(probabilities[label]),
                    "predicted_probability": float(probabilities[prediction]),
                    "sample_id": str(metadata_rows[dataset_index].get("sample_id", dataset_index)),
                    "source": str(metadata_rows[dataset_index].get("source", "unknown")),
                }
            )
    return rows


def _select_examples(records: list[dict[str, object]], *, label: int, n_examples: int) -> list[dict[str, object]]:
    subset = [row for row in records if int(row["label"]) == label]
    subset.sort(
        key=lambda row: (int(bool(row["correct"])), float(row["true_class_probability"])),
        reverse=True,
    )
    return subset[:n_examples]


def _select_showcase_examples(records: list[dict[str, object]]) -> list[dict[str, object]]:
    correct_real = [
        row for row in records if int(row["label"]) == 0 and bool(row["correct"])
    ]
    correct_real.sort(key=lambda row: float(row["true_class_probability"]), reverse=True)

    correct_improved = [
        row for row in records if int(row["label"]) == 1 and bool(row["correct"])
    ]
    correct_improved.sort(key=lambda row: float(row["true_class_probability"]), reverse=True)

    incorrect = [row for row in records if not bool(row["correct"])]
    incorrect.sort(key=lambda row: float(row["predicted_probability"]), reverse=True)

    if not correct_real:
        raise RuntimeError("No correctly classified real spectra available for the selected split.")
    if not correct_improved:
        raise RuntimeError("No correctly classified improved simulated spectra available for the selected split.")
    if not incorrect:
        raise RuntimeError("No incorrectly classified spectra available for the selected split.")

    showcased = []
    for category, row in [
        ("correct_real", correct_real[0]),
        ("correct_improved_simulated", correct_improved[0]),
        ("incorrect", incorrect[0]),
    ]:
        updated = dict(row)
        updated["showcase_category"] = category
        showcased.append(updated)
    return showcased


def _default_output_path(run_dir: Path, split: str, *, selection_mode: str) -> Path:
    if selection_mode == "showcase_three":
        return run_dir / "figures" / f"{split}_cam_showcase_three_examples.png"
    return run_dir / "figures" / f"{split}_real_vs_improved_cam_pairs.png"


def _load_spectrum_map(dill_path: Path) -> dict[str, object]:
    spectra = load_spectrum_collection(dill_path)
    return {str(getattr(spec, "name", f"sample_{index}")): spec for index, spec in enumerate(spectra)}


def _resolve_original_simulated_dill(improved_dill: Path) -> Path | None:
    summary_path = improved_dill.parent / "correction_summary.json"
    if not summary_path.exists():
        return None
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    for row in payload.get("outputs", []):
        output_path = Path(str(row.get("output_dill", "")))
        if output_path.resolve() == improved_dill.resolve():
            input_dill = row.get("input_dill")
            if input_dill:
                return Path(str(input_dill))
    return None


def _signal_for_spectrum(spec: object, config: TrainingConfig) -> np.ndarray:
    return extract_signal(
        spec,
        signal_mode=config.signal_mode,
        start_channel=config.start_channel,
        end_channel=config.end_channel,
    )


def _composition_label(spec: object) -> str:
    cl_value = float(spec.composition.loc[17, "w%\nel/el"])
    fe_value = float(spec.composition.loc[26, "w%\nel/el"])
    return f"Cl={cl_value:.4g}, Fe={fe_value:.4g} wt%"


def _sample_heading(*, row: dict[str, object], spec: object | None) -> str:
    label = int(row["label"])
    prediction = int(row["prediction"])
    category = str(row.get("showcase_category", ""))
    if category == "correct_real":
        prefix = "Correct Real"
    elif category == "correct_improved_simulated":
        prefix = "Correct Improved Simulated"
    elif category == "incorrect":
        prefix = "Incorrect Classification"
    else:
        prefix = "Real" if label == 0 else "Improved Simulated"

    if label == 1 and spec is not None:
        sample_line = _composition_label(spec)
    else:
        sample_line = str(row["sample_id"])

    predicted_name = "Real" if prediction == 0 else "Improved Simulated"
    return (
        f"{prefix}\n"
        f"{sample_line}\n"
        f"p(true)={float(row['true_class_probability']):.3f} pred={predicted_name}"
    )


def _render_showcase_figure(
    *,
    dataset: Any,
    showcased_rows: list[dict[str, object]],
    model: torch.nn.Module,
    device: torch.device,
    real_spectra: dict[str, object],
    improved_spectra: dict[str, object],
    config: TrainingConfig,
    cli_args: argparse.Namespace,
    run_dir: Path,
    checkpoint_path: Path,
    output_path: Path,
) -> None:
    plt = _load_pyplot()
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    target_layer = target_layer_for_model(model)
    cam_generator = GradCAM(model, target_layer)
    selected_summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "checkpoint_path": str(checkpoint_path),
        "actual_backbone": resolve_actual_backbone(config.backbone, model.state_dict()),
        "split": cli_args.split,
        "selection_mode": cli_args.selection_mode,
        "real_dill": str(config.real_dill),
        "improved_simulated_dill": [str(path) for path in config.simulated_dill or []],
        "selected_samples": [],
    }
    improved_dill = config.simulated_dill[0]
    original_input_dill = _resolve_original_simulated_dill(improved_dill)
    selected_summary["original_input_dill"] = str(original_input_dill) if original_input_dill is not None else None

    fig, axes = plt.subplots(
        len(showcased_rows),
        2,
        figsize=(16, max(5.8 * len(showcased_rows), 8.0)),
        gridspec_kw={"width_ratios": [1.35, 2.15]},
    )
    if len(showcased_rows) == 1:
        axes = np.asarray([axes])

    try:
        for row_index, row in enumerate(showcased_rows):
            dataset_index = int(row["dataset_index"])
            label = int(row["label"])
            image_np = dataset.images[dataset_index]
            image_tensor = torch.as_tensor(image_np, dtype=torch.float32).unsqueeze(0).to(device)
            _, cam = cam_generator.compute(image_tensor, class_index=label)
            overlay = _cam_overlay(image_np, cam)

            sample_id = str(row["sample_id"])
            if label == 0:
                spec = real_spectra.get(sample_id)
            else:
                spec = improved_spectra.get(sample_id)
            if spec is None:
                raise KeyError(f"Missing spectrum data for sample '{sample_id}'.")
            cam_axis = axes[row_index, 0]
            cam_axis.imshow(overlay)
            cam_axis.axis("off")
            cam_axis.set_title(_sample_heading(row=row, spec=spec), fontsize=15)

            signal_axis = axes[row_index, 1]
            signal = _signal_for_spectrum(spec, config)
            channel_axis = np.arange(
                config.start_channel,
                config.start_channel + signal.shape[0],
                dtype=np.int64,
            )
            if label == 0:
                signal_axis.plot(channel_axis, signal, color="#1f77b4", linewidth=1.8, label="real spectrum")
            else:
                signal_axis.plot(
                    channel_axis,
                    signal,
                    color="#2ca02c",
                    linewidth=1.9,
                    label="improved simulated",
                )
            signal_axis.set_ylabel(config.signal_mode, fontsize=13)
            signal_axis.set_xlabel("Channel", fontsize=13)
            signal_axis.tick_params(axis="both", labelsize=11)
            signal_axis.grid(alpha=0.25)
            signal_axis.legend(loc="upper right", fontsize=11)

            selected_summary["selected_samples"].append(
                {
                    "showcase_category": str(row["showcase_category"]),
                    "sample_id": sample_id,
                    "label": label,
                    "prediction": int(row["prediction"]),
                    "true_class_probability": float(row["true_class_probability"]),
                    "source": str(row["source"]),
                    "composition_label": _composition_label(spec) if label == 1 else None,
                }
            )
    finally:
        cam_generator.close()

    legend_handles = [
        Line2D([0], [0], color="#1f77b4", linewidth=1.8, label="Real spectrum"),
        Line2D([0], [0], color="#2ca02c", linewidth=1.8, label="Improved simulated spectrum"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=2,
        frameon=True,
        title="Color Coding",
        fontsize=12,
        title_fontsize=13,
    )
    color_mapper = plt.cm.ScalarMappable(cmap="inferno", norm=Normalize(vmin=0.0, vmax=1.0))
    color_mapper.set_array([])
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, wspace=0.18, hspace=0.38)
    colorbar_axis = fig.add_axes([0.028, 0.18, 0.014, 0.6])
    colorbar = fig.colorbar(color_mapper, cax=colorbar_axis)
    colorbar.ax.yaxis.set_ticks_position("left")
    colorbar.ax.yaxis.set_label_position("left")
    colorbar.ax.tick_params(labelsize=11)
    colorbar.set_label("CAM intensity", fontsize=13)
    fig.suptitle(
        f"Grad-CAM Showcase: Real, Improved Simulated, and Misclassified Examples ({cli_args.split} split)",
        fontsize=18,
        y=0.995,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    summary_path = output_path.with_suffix(".json")
    save_json(summary_path, selected_summary)
    print(f"Wrote CAM figure to {output_path}")
    print(f"Wrote selection summary to {summary_path}")


def main() -> None:
    cli_args = parse_args()
    run_dir = cli_args.run_dir
    checkpoint_path = cli_args.checkpoint or (run_dir / "best_model.pt")
    output_path = cli_args.output_path or _default_output_path(
        run_dir,
        cli_args.split,
        selection_mode=cli_args.selection_mode,
    )

    config = load_run_config(run_dir)
    dataset, train_indices, val_indices, test_indices = build_dataset_and_splits(config)
    split_indices = _split_indices(cli_args.split, train_indices, val_indices, test_indices)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actual_backbone = resolve_actual_backbone(config.backbone, checkpoint["model_state_dict"])
    requested_device = cli_args.device
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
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
    if cli_args.selection_mode == "showcase_three":
        if not config.simulated_dill:
            raise RuntimeError("Run config does not contain a simulated dill path.")
        improved_dill = config.simulated_dill[0]
        original_input_dill = _resolve_original_simulated_dill(improved_dill)
        real_spectra = _load_spectrum_map(config.real_dill)
        improved_spectra = _load_spectrum_map(improved_dill)
        showcased_rows = _select_showcase_examples(records)
        _render_showcase_figure(
            dataset=dataset,
            showcased_rows=showcased_rows,
            model=model,
            device=device,
            real_spectra=real_spectra,
            improved_spectra=improved_spectra,
            config=config,
            cli_args=cli_args,
            run_dir=run_dir,
            checkpoint_path=checkpoint_path,
            output_path=output_path,
        )
        return

    real_rows = _select_examples(records, label=0, n_examples=cli_args.n_pairs)
    simulated_rows = _select_examples(records, label=1, n_examples=cli_args.n_pairs)
    n_rows = min(len(real_rows), len(simulated_rows))
    if n_rows == 0:
        raise RuntimeError(f"No samples available for CAM plotting in split '{cli_args.split}'.")
    real_rows = real_rows[:n_rows]
    simulated_rows = simulated_rows[:n_rows]

    plt = _load_pyplot()
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    target_layer = target_layer_for_model(model)
    cam_generator = GradCAM(model, target_layer)

    selected_summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "checkpoint_path": str(checkpoint_path),
        "actual_backbone": actual_backbone,
        "split": cli_args.split,
        "real_dill": str(config.real_dill),
        "improved_simulated_dill": [str(path) for path in config.simulated_dill or []],
        "selected_real": [],
        "selected_improved_simulated": [],
    }

    if not config.simulated_dill:
        raise RuntimeError("Run config does not contain a simulated dill path.")
    improved_dill = config.simulated_dill[0]
    original_input_dill = _resolve_original_simulated_dill(improved_dill)
    selected_summary["original_input_dill"] = str(original_input_dill) if original_input_dill is not None else None

    real_spectra = _load_spectrum_map(config.real_dill)
    improved_spectra = _load_spectrum_map(improved_dill)
    original_spectra = _load_spectrum_map(original_input_dill) if original_input_dill is not None else {}

    fig, axes = plt.subplots(n_rows, 4, figsize=(20, max(4.8 * n_rows, 4.8)))
    if n_rows == 1:
        axes = np.asarray([axes])

    try:
        for row_index, (real_row, sim_row) in enumerate(zip(real_rows, simulated_rows, strict=False)):
            for col_index, row in enumerate([real_row, sim_row]):
                dataset_index = int(row["dataset_index"])
                label = int(row["label"])
                image_np = dataset.images[dataset_index]
                image_tensor = torch.as_tensor(image_np, dtype=torch.float32).unsqueeze(0).to(device)
                _, cam = cam_generator.compute(image_tensor, class_index=label)
                overlay = _cam_overlay(image_np, cam)

                axis = axes[row_index, col_index * 2]
                axis.imshow(overlay)
                axis.axis("off")
                class_name = "Real" if label == 0 else "Improved Simulated"
                axis.set_title(
                    f"{class_name}\n"
                    f"{row['sample_id']}\n"
                    f"p(true)={float(row['true_class_probability']):.3f} "
                    f"pred={int(row['prediction'])}"
                )
                summary_row = {
                    "sample_id": row["sample_id"],
                    "dataset_index": dataset_index,
                    "prediction": int(row["prediction"]),
                    "true_class_probability": float(row["true_class_probability"]),
                    "source": row["source"],
                }
                if label == 0:
                    selected_summary["selected_real"].append(summary_row)
                else:
                    selected_summary["selected_improved_simulated"].append(summary_row)

            real_sample_id = str(real_row["sample_id"])
            sim_sample_id = str(sim_row["sample_id"])
            real_spec = real_spectra.get(real_sample_id)
            improved_spec = improved_spectra.get(sim_sample_id)
            original_spec = original_spectra.get(sim_sample_id)
            if real_spec is None or improved_spec is None:
                raise KeyError(
                    f"Missing spectrum data for CAM plot row {row_index}: "
                    f"real={real_sample_id in real_spectra} improved={sim_sample_id in improved_spectra}"
                )

            channel_axis_real = np.arange(
                config.start_channel,
                config.start_channel + _signal_for_spectrum(real_spec, config).shape[0],
                dtype=np.int64,
            )
            real_signal = _signal_for_spectrum(real_spec, config)
            improved_signal = _signal_for_spectrum(improved_spec, config)
            channel_axis_sim = np.arange(
                config.start_channel,
                config.start_channel + improved_signal.shape[0],
                dtype=np.int64,
            )
            original_signal = _signal_for_spectrum(original_spec, config) if original_spec is not None else None

            real_axis = axes[row_index, 1]
            real_axis.plot(channel_axis_real, real_signal, color="#1f77b4", linewidth=1.6)
            real_axis.set_title(f"Real Spectrum\n{real_sample_id}")
            real_axis.set_ylabel(config.signal_mode)
            real_axis.grid(alpha=0.25)

            sim_axis = axes[row_index, 3]
            if original_signal is not None:
                sim_axis.plot(channel_axis_sim, original_signal, label="input simulated", color="#d62728", linewidth=1.4)
            sim_axis.plot(channel_axis_sim, improved_signal, label="improved simulated", color="#2ca02c", linewidth=1.6)
            sim_axis.set_title(f"Simulated Spectra\n{sim_sample_id}")
            sim_axis.set_ylabel(config.signal_mode)
            sim_axis.grid(alpha=0.25)
            sim_axis.legend(loc="upper right", fontsize=8)

            y_series = [real_signal, improved_signal]
            if original_signal is not None:
                y_series.append(original_signal)
            y_min = min(float(series.min()) for series in y_series)
            y_max = max(float(series.max()) for series in y_series)
            y_span = y_max - y_min
            padding = 0.05 * y_span if y_span > 1e-8 else max(1e-3, 0.05 * max(abs(y_max), 1.0))
            shared_ylim = (y_min - padding, y_max + padding)
            real_axis.set_ylim(*shared_ylim)
            sim_axis.set_ylim(*shared_ylim)
    finally:
        cam_generator.close()

    for axis in [axes[-1, 1], axes[-1, 3]]:
        axis.set_xlabel("Channel")

    legend_handles = [
        Line2D([0], [0], color="#1f77b4", linewidth=1.8, label="Real spectrum"),
        Line2D([0], [0], color="#d62728", linewidth=1.6, label="Input simulated spectrum"),
        Line2D([0], [0], color="#2ca02c", linewidth=1.8, label="Improved simulated spectrum"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.975),
        ncol=3,
        frameon=True,
        title="Color Coding",
    )
    color_mapper = plt.cm.ScalarMappable(cmap="inferno", norm=Normalize(vmin=0.0, vmax=1.0))
    color_mapper.set_array([])
    fig.subplots_adjust(left=0.12, right=0.98, top=0.84, wspace=0.28, hspace=0.4)
    colorbar_axis = fig.add_axes([0.035, 0.18, 0.015, 0.58])
    colorbar = fig.colorbar(color_mapper, cax=colorbar_axis)
    colorbar.ax.yaxis.set_ticks_position("left")
    colorbar.ax.yaxis.set_label_position("left")
    colorbar.set_label("CAM intensity")

    fig.suptitle(
        f"Grad-CAM and Spectra: Real vs Improved Simulated ({cli_args.split} split)",
        fontsize=14,
        y=0.995,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    summary_path = output_path.with_suffix(".json")
    save_json(summary_path, selected_summary)
    print(f"Wrote CAM figure to {output_path}")
    print(f"Wrote selection summary to {summary_path}")


if __name__ == "__main__":
    main()
