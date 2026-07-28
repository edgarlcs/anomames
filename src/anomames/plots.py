from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def plot_curves(predictions: dict[str, pd.DataFrame], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, frame in predictions.items():
        RocCurveDisplay.from_predictions(frame["label"], frame["score"], name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(frame["label"], frame["score"], name=name, ax=axes[1])
    axes[0].set_title("Test ROC")
    axes[1].set_title("Test precision–recall")
    fig.tight_layout()
    fig.savefig(output / "roc_pr_curves.png", dpi=160)
    plt.close(fig)


def plot_score_distribution(frame: pd.DataFrame, threshold: float, output: Path, model: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    labeled = frame.assign(class_name=frame["label"].map({0: "normal", 1: "anomalous"}))
    fig, axis = plt.subplots(figsize=(8, 5))
    sns.histplot(labeled, x="score", hue="class_name", stat="density", common_norm=False, bins=40, ax=axis)
    axis.axvline(threshold, color="black", linestyle="--", label="validation threshold")
    axis.set_title(f"{model}: test anomaly scores")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / f"{model}_score_distribution.png", dpi=160)
    plt.close(fig)

