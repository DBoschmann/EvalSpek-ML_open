from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from regression.domain.metrics import classification_metrics

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
except ImportError:  # pragma: no cover
    LogisticRegression = None
    MLPClassifier = None
    SVC = None

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


@dataclass
class DomainClassifierResult:
    model_name: str
    metrics: dict[str, object]
    estimator: Any


def build_domain_classification_problem(real_features: np.ndarray, other_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.concatenate([real_features, other_features], axis=0)
    y = np.concatenate(
        [
            np.zeros(real_features.shape[0], dtype=np.int64),
            np.ones(other_features.shape[0], dtype=np.int64),
        ],
        axis=0,
    )
    return x, y


def _binary_train_test_split(
    x: np.ndarray,
    y: np.ndarray,
    *,
    test_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    test_indices: list[int] = []
    for label in np.unique(y):
        label_indices = np.where(y == label)[0]
        shuffled = rng.permutation(label_indices)
        test_count = max(1, int(round(shuffled.shape[0] * test_fraction)))
        test_indices.extend(shuffled[:test_count].tolist())
        train_indices.extend(shuffled[test_count:].tolist())
    train_array = np.asarray(train_indices, dtype=np.int64)
    test_array = np.asarray(test_indices, dtype=np.int64)
    return x[train_array], x[test_array], y[train_array], y[test_array]


def _binary_log_loss(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_score = np.clip(np.asarray(y_score, dtype=np.float64), 1e-8, 1.0 - 1e-8)
    y_true = np.asarray(y_true, dtype=np.float64)
    return float(-np.mean(y_true * np.log(y_score) + (1.0 - y_true) * np.log(1.0 - y_score)))


def train_sklearn_classifier(model_name: str, x: np.ndarray, y: np.ndarray, *, seed: int = 42) -> DomainClassifierResult:
    x_train, x_test, y_train, y_test = _binary_train_test_split(x, y, test_fraction=0.2, seed=seed)

    if model_name == "logistic_regression":
        if LogisticRegression is None:
            raise ImportError("scikit-learn is required for logistic_regression domain classifiers.")
        estimator = LogisticRegression(max_iter=2000, random_state=seed)
    elif model_name == "svm":
        if SVC is None:
            raise ImportError("scikit-learn is required for svm domain classifiers.")
        estimator = SVC(probability=True, random_state=seed)
    elif model_name == "xgboost":
        if XGBClassifier is None:
            raise ImportError("xgboost is not installed.")
        estimator = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
        )
    elif model_name == "mlp":
        if MLPClassifier is None:
            raise ImportError("scikit-learn is required for mlp domain classifiers.")
        estimator = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, random_state=seed)
    else:
        raise ValueError(f"Unsupported domain classifier '{model_name}'.")

    estimator.fit(x_train, y_train)
    y_pred = estimator.predict(x_test)
    y_score = estimator.predict_proba(x_test)[:, 1] if hasattr(estimator, "predict_proba") else None
    metrics = classification_metrics(y_test, y_pred, y_score)
    if y_score is not None:
        metrics["log_loss"] = _binary_log_loss(y_test, y_score)
    return DomainClassifierResult(model_name=model_name, metrics=metrics, estimator=estimator)


class SmallCNNClassifier(nn.Module):
    def __init__(self, input_length: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(64),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 64, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.dim() == 2:
            inputs = inputs.unsqueeze(1)
        return self.head(self.encoder(inputs)).squeeze(-1)


def train_cnn_classifier(
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int = 5,
    batch_size: int = 32,
    seed: int = 42,
) -> DomainClassifierResult:
    torch.manual_seed(seed)
    x_train, x_test, y_train, y_test = _binary_train_test_split(x, y, test_fraction=0.2, seed=seed)
    train_dataset = TensorDataset(
        torch.as_tensor(x_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = SmallCNNClassifier(input_length=x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        for batch_inputs, batch_targets in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_inputs), batch_targets)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(x_test, dtype=torch.float32))
        scores = torch.sigmoid(logits).cpu().numpy()
    predictions = (scores >= 0.5).astype(np.int64)
    metrics = classification_metrics(y_test, predictions, scores)
    metrics["log_loss"] = _binary_log_loss(y_test, scores)
    return DomainClassifierResult(model_name="cnn", metrics=metrics, estimator=model)
