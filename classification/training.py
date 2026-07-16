from __future__ import annotations

import json
import random
import sys
import copy
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.data import (
    GADFImageDataset,
    PreparedClassificationDataset,
    build_real_vs_simulated_dataset,
    build_real_vs_simulated_dataset_from_classification_dill,
    stratified_split_indices,
)
from classification.metrics import binary_classification_metrics
from classification.models import build_classifier


DEFAULT_REAL_DILL = Path("data/dills/spectra_list.dill")
DEFAULT_SIMULATED_DILL = Path("data/dills/data_sim_paired_real.dill")
DEFAULT_RUNS_DIR = Path("classification/runs")
DEFAULT_STUDIES_DIR = Path("classification/studies")


@dataclass
class EpochResult:
    loss: float
    metrics: dict[str, object]


@dataclass
class TrainingConfig:
    classification_dill: Path | None = None
    real_dill: Path = DEFAULT_REAL_DILL
    simulated_dill: list[Path] | None = None
    signal_mode: str = "log_normalized"
    representation_mode: str = "gadf_gasf_mtf"
    start_channel: int = 120
    end_channel: int = 12000
    image_size: int = 64
    balance_mode: str = "undersample"
    max_per_class: int | None = None
    batch_size: int = 16
    epochs: int = 20
    lr: float = 3e-4
    weight_decay: float = 1e-4
    val_fraction: float = 0.1
    test_fraction: float = 0.2
    seed: int = 42
    num_workers: int = 0
    base_channels: int = 32
    backbone: str = "auto"
    patience: int = 5
    run_name: str | None = None
    output_root: Path = DEFAULT_RUNS_DIR
    fixed_split_manifest: Path | None = None
    smoke: bool = False
    save_checkpoints: bool = True

    def normalized(self) -> "TrainingConfig":
        resolved = TrainingConfig(**asdict(self))
        resolved.classification_dill = Path(resolved.classification_dill) if resolved.classification_dill is not None else None
        if resolved.simulated_dill is None:
            resolved.simulated_dill = [DEFAULT_SIMULATED_DILL]
        else:
            resolved.simulated_dill = [Path(path) for path in resolved.simulated_dill]
        resolved.real_dill = Path(resolved.real_dill)
        resolved.output_root = Path(resolved.output_root)
        resolved.fixed_split_manifest = Path(resolved.fixed_split_manifest) if resolved.fixed_split_manifest is not None else None
        if resolved.smoke:
            resolved.epochs = 1
            resolved.max_per_class = 8 if resolved.max_per_class is None else min(resolved.max_per_class, 8)
            resolved.image_size = min(resolved.image_size, 32)
            resolved.batch_size = min(resolved.batch_size, 4)
        return resolved


@dataclass
class TrainingArtifacts:
    run_dir: Path
    checkpoint_path: Path | None
    config: TrainingConfig
    dataset: PreparedClassificationDataset
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    history: list[dict[str, object]]
    best_epoch: int
    best_val_accuracy: float
    validation: EpochResult
    test: EpochResult
    device: str

    def to_metrics_payload(self) -> dict[str, object]:
        split_summary = {
            "train": int(self.train_indices.shape[0]),
            "val": int(self.val_indices.shape[0]),
            "test": int(self.test_indices.shape[0]),
        }
        return {
            "best_epoch": self.best_epoch,
            "best_val_accuracy": self.best_val_accuracy,
            "dataset_class_counts": self.dataset.class_counts,
            "split_summary": split_summary,
            "fixed_split_manifest": (
                str(self.config.fixed_split_manifest)
                if self.config.fixed_split_manifest is not None
                else None
            ),
            "backbone": self.config.backbone,
            "representation_mode": self.config.representation_mode,
            "image_channels": int(self.dataset.images.shape[1]),
            "input_ndim": int(self.dataset.images.ndim),
            "validation": asdict(self.validation),
            "test": asdict(self.test),
            "device": self.device,
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path is not None else None,
        }


class TrialPrunedSignal(Exception):
    """Internal signal used by the Optuna study runner."""


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def save_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def config_to_dict(config: TrainingConfig) -> dict[str, object]:
    return {key: _jsonable(value) for key, value in asdict(config).items()}


def build_run_dir(output_root: Path, run_name: str | None, *, prefix: str = "real_vs_simulated_gadf") -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    resolved_name = run_name or f"{prefix}_{timestamp}"
    run_dir = output_root / resolved_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _canonical_split_source(*, source: str, label: int) -> str:
    if int(label) == 0:
        return "real"
    if source in {"simulated", "improved_simulated"}:
        return "simulated"
    return source


def _item_key(*, source: str, sample_id: str, label: int, occurrence: int) -> str:
    canonical_source = _canonical_split_source(source=source, label=label)
    return f"{canonical_source}::{sample_id}::{occurrence}"


def _parse_item_key(key: str) -> tuple[str, str, int]:
    source, separator, remainder = key.partition("::")
    if not separator:
        raise ValueError(f"Invalid dataset item key '{key}'.")
    sample_id, separator, occurrence_text = remainder.rpartition("::")
    if not separator:
        raise ValueError(f"Invalid dataset item key '{key}'.")
    return source, sample_id, int(occurrence_text)


def dataset_item_keys(dataset: PreparedClassificationDataset) -> list[str]:
    counts_by_base_key: dict[str, int] = {}
    keys: list[str] = []
    for index, sample_id in enumerate(dataset.sample_ids):
        row = dataset.metadata_rows[index] if index < len(dataset.metadata_rows) else {}
        label = int(dataset.labels[index])
        source = str(row.get("source", "unknown"))
        canonical_source = _canonical_split_source(source=source, label=label)
        base_key = f"{canonical_source}::{sample_id}"
        occurrence = counts_by_base_key.get(base_key, 0)
        counts_by_base_key[base_key] = occurrence + 1
        keys.append(_item_key(source=source, sample_id=sample_id, label=label, occurrence=occurrence))
    return keys


def write_fixed_split_manifest(
    path: Path,
    dataset: PreparedClassificationDataset,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    test_indices: np.ndarray,
    *,
    metadata: dict[str, object] | None = None,
) -> Path:
    item_keys = dataset_item_keys(dataset)

    def _split_rows(indices: np.ndarray) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for raw_index in indices.tolist():
            index = int(raw_index)
            dataset_row = dataset.metadata_rows[index] if index < len(dataset.metadata_rows) else {}
            rows.append(
                {
                    "key": item_keys[index],
                    "sample_id": dataset.sample_ids[index],
                    "source": str(dataset_row.get("source", "unknown")),
                    "label": int(dataset.labels[index]),
                }
            )
        return rows

    payload = {
        "format": "classification_fixed_split_manifest_v1",
        "dataset_size": int(dataset.labels.shape[0]),
        "class_counts": dataset.class_counts,
        "splits": {
            "train": _split_rows(train_indices),
            "val": _split_rows(val_indices),
            "test": _split_rows(test_indices),
        },
        "metadata": metadata or {},
    }
    save_json(path, payload)
    return path


def _fixed_split_indices(
    dataset: PreparedClassificationDataset,
    manifest_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = payload.get("splits")
    if not isinstance(splits, dict):
        raise ValueError(f"Expected 'splits' mapping in {manifest_path}.")

    dataset_keys = dataset_item_keys(dataset)
    key_to_index: dict[str, int] = {}
    for index, item_key in enumerate(dataset_keys):
        if item_key in key_to_index:
            raise ValueError(f"Duplicate dataset item key '{item_key}' while reading {manifest_path}.")
        key_to_index[item_key] = index

    assigned_indices: list[int] = []
    split_indices: list[np.ndarray] = []
    for split_name in ("train", "val", "test"):
        split_rows = splits.get(split_name)
        if not isinstance(split_rows, list):
            raise ValueError(f"Expected split '{split_name}' to be a list in {manifest_path}.")
        indices: list[int] = []
        for row in split_rows:
            if not isinstance(row, dict):
                raise ValueError(f"Split '{split_name}' in {manifest_path} contains a non-dict row.")
            item_key_value = row.get("key")
            if not isinstance(item_key_value, str):
                raise ValueError(f"Split '{split_name}' in {manifest_path} is missing a string 'key'.")
            _, _, occurrence = _parse_item_key(item_key_value)
            sample_id = str(row.get("sample_id", ""))
            label = int(row.get("label", -1))
            source = str(row.get("source", "unknown"))
            item_key = _item_key(source=source, sample_id=sample_id, label=label, occurrence=occurrence)
            if item_key not in key_to_index:
                raise KeyError(f"Fixed split item '{item_key}' from {manifest_path} is missing in the current dataset.")
            indices.append(int(key_to_index[item_key]))
        split_indices.append(np.asarray(indices, dtype=np.int64))
        assigned_indices.extend(indices)

    unique_assigned = set(assigned_indices)
    if len(unique_assigned) != len(assigned_indices):
        raise ValueError(f"Fixed split manifest {manifest_path} assigns at least one dataset item multiple times.")

    train_indices, val_indices, test_indices = split_indices
    return train_indices, val_indices, test_indices


def _loader_for_split(
    images: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = GADFImageDataset(images[indices], labels[indices])
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def _class_weight_tensor(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.as_tensor(weights, dtype=torch.float32, device=device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> EpochResult:
    model.train()
    losses: list[float] = []
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    y_score: list[np.ndarray] = []

    for batch_images, batch_labels in loader:
        batch_images = batch_images.to(device)
        batch_labels = batch_labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_images)
        loss = criterion(logits, batch_labels)
        loss.backward()
        optimizer.step()

        losses.append(float(loss.item()))
        probabilities = torch.softmax(logits.detach(), dim=1)[:, 1]
        predictions = torch.argmax(logits.detach(), dim=1)
        y_true.append(batch_labels.detach().cpu().numpy())
        y_pred.append(predictions.cpu().numpy())
        y_score.append(probabilities.cpu().numpy())

    metrics = binary_classification_metrics(
        np.concatenate(y_true, axis=0),
        np.concatenate(y_pred, axis=0),
        np.concatenate(y_score, axis=0),
    )
    return EpochResult(loss=float(np.mean(losses)), metrics=metrics)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> EpochResult:
    model.eval()
    losses: list[float] = []
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    y_score: list[np.ndarray] = []

    for batch_images, batch_labels in loader:
        batch_images = batch_images.to(device)
        batch_labels = batch_labels.to(device)
        logits = model(batch_images)
        loss = criterion(logits, batch_labels)
        losses.append(float(loss.item()))

        probabilities = torch.softmax(logits, dim=1)[:, 1]
        predictions = torch.argmax(logits, dim=1)
        y_true.append(batch_labels.cpu().numpy())
        y_pred.append(predictions.cpu().numpy())
        y_score.append(probabilities.cpu().numpy())

    metrics = binary_classification_metrics(
        np.concatenate(y_true, axis=0),
        np.concatenate(y_pred, axis=0),
        np.concatenate(y_score, axis=0),
    )
    return EpochResult(loss=float(np.mean(losses)), metrics=metrics)


def build_dataset_and_splits(config: TrainingConfig) -> tuple[PreparedClassificationDataset, np.ndarray, np.ndarray, np.ndarray]:
    dataset_balance_mode = config.balance_mode
    dataset_max_per_class = config.max_per_class
    if config.fixed_split_manifest is not None:
        dataset_balance_mode = "none"
        dataset_max_per_class = None

    if config.classification_dill is not None:
        dataset = build_real_vs_simulated_dataset_from_classification_dill(
            classification_dill=config.classification_dill,
            signal_mode=config.signal_mode,
            start_channel=config.start_channel,
            end_channel=config.end_channel,
            image_size=config.image_size,
            representation_mode=config.representation_mode,
            balance_mode=dataset_balance_mode,
            max_per_class=dataset_max_per_class,
            seed=config.seed,
        )
    else:
        dataset = build_real_vs_simulated_dataset(
            real_dill=config.real_dill,
            simulated_dills=config.simulated_dill,
            signal_mode=config.signal_mode,
            start_channel=config.start_channel,
            end_channel=config.end_channel,
            image_size=config.image_size,
            representation_mode=config.representation_mode,
            balance_mode=dataset_balance_mode,
            max_per_class=dataset_max_per_class,
            seed=config.seed,
        )
    if config.fixed_split_manifest is not None:
        train_indices, val_indices, test_indices = _fixed_split_indices(dataset, config.fixed_split_manifest)
    else:
        train_indices, val_indices, test_indices = stratified_split_indices(
            dataset.labels,
            test_fraction=config.test_fraction,
            val_fraction=config.val_fraction,
            seed=config.seed,
        )
    return dataset, train_indices, val_indices, test_indices


def split_prepared_dataset(config: TrainingConfig, dataset: PreparedClassificationDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if config.fixed_split_manifest is not None:
        return _fixed_split_indices(dataset, config.fixed_split_manifest)
    return stratified_split_indices(
        dataset.labels,
        test_fraction=config.test_fraction,
        val_fraction=config.val_fraction,
        seed=config.seed,
    )


def train_classifier(
    config: TrainingConfig,
    *,
    run_dir: Path | None = None,
    trial: Any | None = None,
) -> TrainingArtifacts:
    config = config.normalized()
    dataset, train_indices, val_indices, test_indices = build_dataset_and_splits(config)
    return train_classifier_on_prepared_dataset(
        config,
        dataset,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        run_dir=run_dir,
        trial=trial,
    )


def train_classifier_on_prepared_dataset(
    config: TrainingConfig,
    dataset: PreparedClassificationDataset,
    *,
    train_indices: np.ndarray | None = None,
    val_indices: np.ndarray | None = None,
    test_indices: np.ndarray | None = None,
    run_dir: Path | None = None,
    trial: Any | None = None,
) -> TrainingArtifacts:
    config = config.normalized()
    set_seed(config.seed)
    if run_dir is None:
        run_dir = build_run_dir(config.output_root, config.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "config.json", config_to_dict(config))

    if train_indices is None or val_indices is None or test_indices is None:
        train_indices, val_indices, test_indices = split_prepared_dataset(config, dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    train_loader = _loader_for_split(
        dataset.images,
        dataset.labels,
        train_indices,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = _loader_for_split(
        dataset.images,
        dataset.labels,
        val_indices,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = _loader_for_split(
        dataset.images,
        dataset.labels,
        test_indices,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )

    torch.set_default_dtype(torch.float32)
    model = build_classifier(
        backbone=config.backbone,
        in_channels=int(dataset.images.shape[1]),
        input_ndim=int(dataset.images.ndim),
        num_classes=2,
        base_channels=config.base_channels,
    ).float().to(device)
    criterion = nn.CrossEntropyLoss(weight=_class_weight_tensor(dataset.labels[train_indices], device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    history: list[dict[str, object]] = []
    best_val_accuracy = float("-inf")
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    checkpoint_path = run_dir / "best_model.pt" if config.save_checkpoints else None

    for epoch in range(1, config.epochs + 1):
        train_result = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_result = evaluate(model, val_loader, criterion, device)

        record = {
            "epoch": epoch,
            "train_loss": train_result.loss,
            "val_loss": val_result.loss,
            "train_metrics": train_result.metrics,
            "val_metrics": val_result.metrics,
        }
        history.append(record)
        print(
            f"[epoch {epoch:03d}] "
            f"train_loss={train_result.loss:.4f} "
            f"val_loss={val_result.loss:.4f} "
            f"val_acc={val_result.metrics['accuracy']:.4f}"
        )

        val_accuracy = float(val_result.metrics["accuracy"])
        if trial is not None:
            trial.report(val_accuracy, step=epoch)
            if trial.should_prune():
                save_json(run_dir / "history.json", {"epochs": history})
                raise TrialPrunedSignal("Optuna trial pruned.")

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            if checkpoint_path is not None:
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_accuracy": val_accuracy,
                        "config": config_to_dict(config),
                    },
                    checkpoint_path,
                )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                print(f"Early stopping after {epoch} epochs without validation improvement.")
                break

    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
    elif best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    validation = evaluate(model, val_loader, criterion, device)
    test = evaluate(model, test_loader, criterion, device)

    artifacts = TrainingArtifacts(
        run_dir=run_dir,
        checkpoint_path=checkpoint_path if checkpoint_path is not None and checkpoint_path.exists() else None,
        config=config,
        dataset=dataset,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        history=history,
        best_epoch=best_epoch,
        best_val_accuracy=best_val_accuracy,
        validation=validation,
        test=test,
        device=device.type,
    )
    save_json(run_dir / "history.json", {"epochs": history})
    save_json(run_dir / "metrics.json", artifacts.to_metrics_payload())
    return artifacts
