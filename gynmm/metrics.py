from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(labels, probabilities, threshold: float = 0.5) -> Dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    specificity = tn / max(tn + fp, 1)
    try:
        auc = roc_auc_score(labels, probabilities)
    except ValueError:
        auc = float("nan")
    try:
        pr_auc = average_precision_score(labels, probabilities)
    except ValueError:
        pr_auc = float("nan")
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "auc": float(auc),
        "pr_auc": float(pr_auc),
        "specificity": float(specificity),
        "threshold": float(threshold),
    }


def aggregate_fold_metrics(rows):
    result = {}
    if not rows:
        return result
    keys = [key for key in rows[0] if key not in {"fold", "split"}]
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=float)
        result[f"{key}_mean"] = float(np.nanmean(values))
        result[f"{key}_std"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
    return result
