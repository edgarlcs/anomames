from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class ThresholdMetrics:
    threshold: float
    precision: float
    recall: float
    specificity: float
    f1: float
    balanced_accuracy: float
    tn: int
    fp: int
    fn: int
    tp: int


def select_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    labels, scores = _validate(labels, scores)
    candidates = np.unique(scores)
    if candidates.size == 1:
        return float(candidates[0])
    best = max(
        candidates,
        key=lambda threshold: (
            f1_score(labels, scores >= threshold, zero_division=0),
            -float(threshold),
        ),
    )
    return float(best)


def threshold_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> ThresholdMetrics:
    labels, scores = _validate(labels, scores)
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    return ThresholdMetrics(
        threshold=float(threshold),
        precision=float(precision_score(labels, predictions, zero_division=0)),
        recall=float(recall_score(labels, predictions, zero_division=0)),
        specificity=float(specificity),
        f1=float(f1_score(labels, predictions, zero_division=0)),
        balanced_accuracy=float(balanced_accuracy_score(labels, predictions)),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def evaluate_predictions(validation: pd.DataFrame, test: pd.DataFrame) -> dict[str, float | int]:
    val_y, val_s = _columns(validation)
    test_y, test_s = _columns(test)
    threshold = select_f1_threshold(val_y, val_s)
    result: dict[str, float | int] = {
        "aupr": float(average_precision_score(test_y, test_s)),
        "auroc": float(roc_auc_score(test_y, test_s)),
        "prevalence": float(test_y.mean()),
    }
    result.update(asdict(threshold_metrics(test_y, test_s, threshold)))
    return result


def stratified_bootstrap_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    samples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    labels, scores = _validate(labels, scores)
    rng = np.random.default_rng(seed)
    class_indices = [np.flatnonzero(labels == value) for value in (0, 1)]
    values = np.empty(samples, dtype=float)
    for index in range(samples):
        draw = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in class_indices])
        values[index] = metric(labels[draw], scores[draw])
    alpha = (1 - confidence) / 2
    return tuple(float(value) for value in np.quantile(values, [alpha, 1 - alpha]))


def _columns(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    missing = {"label", "score"} - set(frame.columns)
    if missing:
        raise ValueError(f"Prediction table is missing columns: {sorted(missing)}")
    return _validate(frame["label"].to_numpy(), frame["score"].to_numpy())


def _validate(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("Labels and scores must be one-dimensional arrays of equal length.")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must all be finite.")
    if set(np.unique(labels)) - {0, 1}:
        raise ValueError("Labels must be binary.")
    return labels, scores

