from __future__ import annotations

import numpy as np


def _binary_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return np.asarray([[tn, fp], [fn, tp]], dtype=np.int64)


def _binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    positive = y_score[y_true == 1]
    negative = y_score[y_true == 0]
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    wins = 0.0
    for pos in positive:
        wins += float(np.sum(pos > negative))
        wins += 0.5 * float(np.sum(pos == negative))
    return wins / float(positive.size * negative.size)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict[str, object]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    confusion = _binary_confusion_matrix(y_true, y_pred)
    tn, fp = confusion[0]
    fn, tp = confusion[1]

    precision_den = tp + fp
    recall_den = tp + fn
    metrics: dict[str, object] = {
        "accuracy": float(np.mean(y_true == y_pred)),
        "precision": float(tp / precision_den) if precision_den else 0.0,
        "recall": float(tp / recall_den) if recall_den else 0.0,
        "confusion_matrix": confusion.tolist(),
    }
    if y_score is not None:
        metrics["roc_auc"] = float(_binary_roc_auc(y_true, np.asarray(y_score, dtype=np.float64)))
    return metrics
