from typing import Dict, Any, Tuple
import numpy as np
from sklearn.metrics import (
    confusion_matrix, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, auc, precision_recall_curve, average_precision_score
)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    metrics["accuracy"] = (y_true == y_pred).mean() if len(y_true) else 0.0
    metrics["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred) if len(y_true) else 0.0
    metrics["precision"] = precision_score(y_true, y_pred, zero_division=0) if len(y_true) else 0.0
    metrics["recall"] = recall_score(y_true, y_pred, zero_division=0) if len(y_true) else 0.0
    metrics["specificity"] = recall_score(y_true, y_pred, pos_label=0, zero_division=0) if len(y_true) else 0.0
    metrics["f1"] = f1_score(y_true, y_pred, zero_division=0) if len(y_true) else 0.0

    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        metrics["roc_auc"] = auc(fpr, tpr)
        precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
        metrics["average_precision"] = average_precision_score(y_true, y_prob)
        metrics["roc_curve"] = (fpr, tpr)
        metrics["pr_curve"] = (precision_curve, recall_curve)
    else:
        metrics["roc_auc"] = 0.0
        metrics["average_precision"] = 0.0
        metrics["roc_curve"] = ([0], [0])
        metrics["pr_curve"] = ([0], [0])

    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred)
    return metrics


def threshold_predictions(logits, threshold: float = 0.5):
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs > threshold).astype(int)
    return preds, probs
