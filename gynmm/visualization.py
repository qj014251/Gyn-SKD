from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve, auc

from configs import base_hparams as H
from .utils import ensure_dir


def configure_fonts() -> None:
    available = {item.name for item in font_manager.fontManager.ttflist}
    for family in H.FONT_FAMILY_CANDIDATES:
        if family in available:
            plt.rcParams["font.sans-serif"] = [family]
            break
    plt.rcParams["axes.unicode_minus"] = False


def _save(fig, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    fig.tight_layout()
    fig.savefig(path, dpi=H.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_ce_curve(history: pd.DataFrame, path: str | Path) -> None:
    configure_fonts()
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot(history["epoch"], history["train_ce"], label="Train CE")
    ax.plot(history["epoch"], history["val_ce"], label="Validation CE")
    best_index = int(history["val_ce"].idxmin())
    ax.axvline(history.loc[best_index, "epoch"], linestyle="--", linewidth=1, label="Best checkpoint")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Training and validation CE")
    ax.legend()
    ax.grid(alpha=0.2)
    _save(fig, path)




def plot_roc_curve(labels, probabilities, path: str | Path, title: str) -> None:
    configure_fonts()
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    fpr, tpr, _ = roc_curve(labels, probabilities)
    score = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot(fpr, tpr, label=f"AUC = {score:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)
    _save(fig, path)


def plot_pr_curve(labels, probabilities, path: str | Path, title: str) -> None:
    configure_fonts()
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    score = auc(recall, precision)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot(recall, precision, label=f"PR-AUC = {score:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.2)
    _save(fig, path)


def plot_confusion(labels, probabilities, path: str | Path, normalised: bool, title: str) -> None:
    configure_fonts()
    predictions = (np.asarray(probabilities) >= 0.5).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1]).astype(float)
    if normalised:
        matrix = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1], ["Negative", "Positive"])
    ax.set_yticks([0, 1], ["Negative", "Positive"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fmt = ".2f" if normalised else ".0f"
    for row in range(2):
        for col in range(2):
            ax.text(col, row, format(matrix[row, col], fmt), ha="center", va="center")
    _save(fig, path)


def plot_fold_roc(prediction_tables: Sequence[pd.DataFrame], path: str | Path, title: str) -> None:
    configure_fonts()
    fig, ax = plt.subplots(figsize=(6.0, 5.4))
    aucs = []
    for index, table in enumerate(prediction_tables, start=1):
        fpr, tpr, _ = roc_curve(table["label"], table["probability"])
        fold_auc = auc(fpr, tpr)
        aucs.append(fold_auc)
        ax.plot(fpr, tpr, alpha=0.45, label=f"Fold {index}: {fold_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{title}\nAUC = {np.mean(aucs):.3f} ± {np.std(aucs, ddof=1):.3f}")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.2)
    _save(fig, path)


def plot_model_comparison(summary: pd.DataFrame, path: str | Path, split: str) -> None:
    configure_fonts()
    mean_col = f"{split}_auc_mean"
    std_col = f"{split}_auc_std"
    fig, ax = plt.subplots(figsize=(max(7.0, len(summary) * 1.2), 5.2))
    positions = np.arange(len(summary))
    ax.bar(positions, summary[mean_col], yerr=summary[std_col], capsize=4)
    ax.set_xticks(positions, summary["code"], rotation=25, ha="right")
    ax.set_ylabel("ROC-AUC")
    ax.set_title(f"Candidate comparison ({split})")
    ax.grid(axis="y", alpha=0.2)
    _save(fig, path)
















def plot_probability_distribution(predictions: pd.DataFrame, path: str | Path, title: str) -> None:
    configure_fonts()
    groups = [
        predictions.loc[predictions.label == 0, "probability"].to_numpy(),
        predictions.loc[predictions.label == 1, "probability"].to_numpy(),
    ]
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    ax.boxplot(groups, labels=["Negative", "Positive"], showmeans=True)
    ax.axhline(0.5, linestyle="--", linewidth=1)
    ax.set_ylabel("Predicted positive probability")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    _save(fig, path)


def plot_gate_distribution(predictions: pd.DataFrame, path: str | Path) -> None:
    if "text_gate_weight" not in predictions.columns:
        return
    configure_fonts()
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    data = [
        predictions.loc[predictions.label == 0, "text_gate_weight"].to_numpy(),
        predictions.loc[predictions.label == 1, "text_gate_weight"].to_numpy(),
    ]
    ax.boxplot(data, labels=["Negative", "Positive"], showmeans=True)
    ax.set_ylabel("Mean text gate weight")
    ax.set_title("Gated-fusion modality weights")
    ax.grid(axis="y", alpha=0.2)
    _save(fig, path)
