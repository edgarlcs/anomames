import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from anomames.metrics import evaluate_predictions, select_f1_threshold, stratified_bootstrap_ci


def test_validation_threshold_is_applied_to_test() -> None:
    validation = pd.DataFrame({"label": [0, 0, 1, 1], "score": [0.1, 0.2, 0.8, 0.9]})
    test = pd.DataFrame({"label": [0, 1, 0, 1], "score": [0.3, 0.7, 0.4, 0.95]})
    result = evaluate_predictions(validation, test)
    assert result["threshold"] == 0.8
    assert result["tp"] == 1
    assert result["fn"] == 1


def test_threshold_tie_breaks_toward_lower_threshold() -> None:
    labels = np.array([0, 1])
    scores = np.array([0.2, 0.8])
    assert select_f1_threshold(labels, scores) == 0.8


def test_bootstrap_is_reproducible() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.3, 0.2, 0.7, 0.9, 0.8])
    first = stratified_bootstrap_ci(labels, scores, roc_auc_score, samples=50, seed=7)
    second = stratified_bootstrap_ci(labels, scores, roc_auc_score, samples=50, seed=7)
    assert first == second

