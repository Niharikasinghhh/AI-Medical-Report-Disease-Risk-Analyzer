"""
src/models/evaluate.py

Reusable evaluation helpers, shared by src/models/train.py and the EDA
notebooks, so metric computation is defined in exactly one place
(section 12: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix,
PR-AUC).
"""

from __future__ import annotations

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report,
)


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        metrics["pr_auc"] = average_precision_score(y_true, y_proba)
    return metrics


def print_report(y_true, y_pred) -> None:
    print(classification_report(y_true, y_pred, zero_division=0))
