"""
evaluate.py: the team's single metric function.

Every metric in the project comes from evaluate_model(), so the report, slides
and notebooks can never disagree because of different metric code.

Model selection metric: PR-AUC (average precision), then F1 and ROC-AUC.
Accuracy is reported only to show why it is misleading (72% base rate).
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_THRESHOLD = 0.5


def get_scores(model, X):
    """Probability of class 1 (canceled). Falls back to a sigmoid of
    decision_function for models without predict_proba (e.g. LinearSVC):
    AUC metrics are unaffected, but the threshold is then not a true probability."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return 1.0 / (1.0 + np.exp(-model.decision_function(X)))
    raise AttributeError("Model has neither predict_proba nor decision_function.")


def evaluate_model(y_true, y_proba, threshold=DEFAULT_THRESHOLD):
    """All metrics at one decision threshold.

    ROC-AUC and PR-AUC use the raw probabilities (threshold-free);
    precision, recall, F1, accuracy and the confusion matrix use the threshold.
    """
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    if len(y_true) != len(y_proba):
        raise ValueError(f"Length mismatch: {len(y_true)} labels vs {len(y_proba)} scores.")
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def evaluate_pipeline(model, X, y, threshold=DEFAULT_THRESHOLD):
    """Score a fitted model on (X, y)."""
    return evaluate_model(y, get_scores(model, X), threshold)


def find_best_threshold(y_true, y_proba):
    """Threshold that maximises F1. Use VALIDATION data only, then reuse it on test."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.where(denom > 0, 2 * precision * recall / np.where(denom > 0, denom, 1), 0.0)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def metrics_to_row(model_name, split, metrics, **extra):
    """Flatten one metrics dict into a results-table row (drops the nested
    confusion matrix; tn/fp/fn/tp stay as columns)."""
    row = {"model": model_name, "split": split, **extra}
    row.update({k: v for k, v in metrics.items() if k != "confusion_matrix"})
    return row


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)