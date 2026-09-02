from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.features.counts import counts_to_feature_matrix
from regression.features.preprocessing import apply_standardization, fit_standardization
from regression.models.reconstructive import build_reconstructive_model


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Configuration must be a JSON object: {path}")
    return payload


def load_csv(path: Path) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Input CSV has no header: {path}")
        channel_columns = [name for name in reader.fieldnames if name.startswith("channel::")]
        target_columns = [name for name in reader.fieldnames if name.startswith("target::")]
        if not channel_columns or not target_columns or "sample_id" not in reader.fieldnames:
            raise ValueError("CSV requires sample_id plus channel::<id> and target::<name> columns.")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Input CSV contains no samples: {path}")
    sample_ids = [row["sample_id"] for row in rows]
    counts = np.asarray([[float(row[name]) for name in channel_columns] for row in rows], dtype=np.float32)
    targets = np.asarray([[float(row[name]) for name in target_columns] for row in rows], dtype=np.float32)
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("Spectrum counts must be finite and non-negative.")
    if not np.all(np.isfinite(targets)):
        raise ValueError("Targets must be finite.")
    return sample_ids, counts, targets, [name.removeprefix("target::") for name in target_columns]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def _device_from_arg(value: str) -> torch.device:
    requested = value
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")
    return torch.device(requested)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_reference_model(
    *, config: dict[str, Any], input_path: Path, checkpoint_path: Path, device: torch.device, overwrite: bool
) -> dict[str, Any]:
    if checkpoint_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite checkpoint without --overwrite: {checkpoint_path}")
    sample_ids, counts, targets, target_names = load_csv(input_path)
    if len(sample_ids) < 8:
        raise ValueError("Reference training requires at least eight samples.")
    seed = int(config["seed"])
    _seed_everything(seed)
    features = counts_to_feature_matrix(counts, use_log1p=True).astype(np.float32)
    train_count = max(4, int(round(0.75 * len(sample_ids))))
    input_stats = fit_standardization(features[:train_count])
    target_stats = fit_standardization(targets[:train_count])
    x_train = apply_standardization(features[:train_count], input_stats)
    y_train = apply_standardization(targets[:train_count], target_stats)

    params = dict(config["model"])
    model = build_reconstructive_model(
        str(config["algorithm"]), input_dim=features.shape[1], target_dim=targets.shape[1], params=params
    ).to(device)
    training = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(training["learning_rate"]), weight_decay=float(training["weight_decay"])
    )
    x_tensor = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    y_tensor = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    history: list[float] = []
    model.train()
    for _ in range(int(training["epochs"])):
        optimizer.zero_grad(set_to_none=True)
        output = model(x_tensor)
        loss = F.mse_loss(output["composition"], y_tensor)
        loss = loss + float(training["reconstruction_weight"]) * F.mse_loss(output["reconstruction"], x_tensor)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu().item()))

    checkpoint = {
        "format_version": "1.0",
        "model_version": "example-autoencoder-v0.1.0",
        "release_status": "synthetic_smoke_only",
        "algorithm": str(config["algorithm"]),
        "params": params,
        "seed": seed,
        "input_dim": int(features.shape[1]),
        "target_dim": int(targets.shape[1]),
        "target_names": target_names,
        "input_transform": "log1p_counts_then_train_standardization",
        "input_scaler": input_stats.as_dict(),
        "target_scaler": target_stats.as_dict(),
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "training_samples": train_count,
        "final_training_loss": history[-1],
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)
    return {"checkpoint": str(checkpoint_path), "sha256": _sha256(checkpoint_path), "final_training_loss": history[-1]}


def run_inference(*, input_path: Path, checkpoint_path: Path, output_dir: Path, device: torch.device) -> dict[str, Any]:
    sample_ids, counts, targets, target_names = load_csv(input_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    required = {
        "format_version", "model_version", "algorithm", "params", "input_dim", "target_dim",
        "target_names", "input_scaler", "target_scaler", "model_state_dict",
    }
    missing = sorted(required.difference(checkpoint))
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {missing}")
    if target_names != list(checkpoint["target_names"]):
        raise ValueError("Input target columns do not match the checkpoint target contract.")
    features = counts_to_feature_matrix(counts, use_log1p=True).astype(np.float32)
    if features.shape[1] != int(checkpoint["input_dim"]):
        raise ValueError("Input channel count does not match the checkpoint.")
    standardized = apply_standardization(features, checkpoint["input_scaler"])
    model = build_reconstructive_model(
        str(checkpoint["algorithm"]),
        input_dim=int(checkpoint["input_dim"]),
        target_dim=int(checkpoint["target_dim"]),
        params=dict(checkpoint["params"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        output = model(torch.as_tensor(standardized, dtype=torch.float32, device=device))
    normalized_predictions = output["composition"].cpu().numpy().astype(np.float32)
    target_stats = checkpoint["target_scaler"]
    predictions = normalized_predictions * np.asarray(target_stats["std"]) + np.asarray(target_stats["mean"])
    reconstruction = output["reconstruction"].cpu().numpy().astype(np.float32)

    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "predictions.csv"
    with prediction_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", *[f"prediction::{name}" for name in target_names]])
        for sample_id, prediction in zip(sample_ids, predictions, strict=True):
            writer.writerow([sample_id, *[f"{float(value):.8f}" for value in prediction]])
    mse = float(np.mean((predictions - targets) ** 2))
    summary = {
        "schema_version": "1.0",
        "status": "ok",
        "scientific_use": "not_validated_synthetic_smoke_only",
        "model_version": checkpoint["model_version"],
        "checkpoint_sha256": _sha256(checkpoint_path),
        "device": str(device),
        "input": str(input_path),
        "samples": len(sample_ids),
        "channels": int(counts.shape[1]),
        "targets": target_names,
        "prediction_mse_on_synthetic_example": mse,
        "reconstruction_shape": list(reconstruction.shape),
        "predictions": str(prediction_path),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the reproducible synthetic EvalSpek-ML reference workflow.")
    parser.add_argument("--mode", choices=["train", "infer", "all"], default="infer")
    parser.add_argument("--config", type=Path, default=Path("configs/examples/autoencoder_cpu.json"))
    parser.add_argument("--input", type=Path, default=Path("examples/data/synthetic_spectra.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/example_autoencoder_v0.1.0.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/reference_workflow"))
    parser.add_argument("--device", default="auto", help="cpu, cuda, cuda:N, or auto")
    parser.add_argument("--overwrite", action="store_true", help="Allow training to replace --checkpoint.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = _read_json(args.config)
    device_setting = args.device
    if device_setting == "auto":
        device_setting = os.environ.get("EVALSPEK_DEVICE", str(config.get("device", "auto")))
    device = _device_from_arg(device_setting)
    payload: dict[str, Any] = {}
    if args.mode in {"train", "all"}:
        payload["training"] = train_reference_model(
            config=config, input_path=args.input, checkpoint_path=args.checkpoint, device=device, overwrite=args.overwrite
        )
    if args.mode in {"infer", "all"}:
        payload["inference"] = run_inference(
            input_path=args.input, checkpoint_path=args.checkpoint, output_dir=args.output_dir, device=device
        )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
