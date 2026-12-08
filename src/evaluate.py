"""
evaluate.py: shared evaluation metrics (Person C).

evaluate_model() computes the metrics reported for each model, so all models are
compared with the same definitions and the same handling of the threshold.

PR-AUC (average precision) is the main metric because only 27.75% of bookings are
canceled. Accuracy is reported for reference only: always predicting "not canceled"
already reaches about 72%.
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
    """Return the predicted probability of class 1 (canceled).

    All models in this project provide predict_proba. For models that do not, the
    sigmoid of decision_function is used: it preserves the ranking, but the values
    are not calibrated probabilities.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return 1.0 / (1.0 + np.exp(-model.decision_function(X)))
    raise AttributeError("Model has neither predict_proba nor decision_function.")


def evaluate_model(y_true, y_proba, threshold=DEFAULT_THRESHOLD):
    """Compute all metrics at one decision threshold.

    ROC-AUC and PR-AUC use the predicted probabilities and do not depend on the
    threshold. Precision, recall, F1, accuracy and the confusion matrix do.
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
    """Compute all metrics for a fitted model on (X, y)."""
    return evaluate_model(y, get_scores(model, X), threshold)


def find_best_threshold(y_true, y_proba):
    """Return the threshold that maximizes F1, and that F1.

    The threshold must be chosen on validation data and then applied unchanged to test.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # The last precision/recall point (recall = 0) has no corresponding threshold.
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.where(denom > 0, 2 * precision * recall / np.where(denom > 0, denom, 1), 0.0)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def metrics_to_row(model_name, split, metrics, **extra):
    """Convert a metrics dictionary into one row of a results table.

    The nested confusion matrix is omitted because tn, fp, fn and tp are columns.
    """
    row = {"model": model_name, "split": split, **extra}
    row.update({k: v for k, v in metrics.items() if k != "confusion_matrix"})
    return row


def save_json(obj, path):
    """Save an object as indented JSON, creating the parent folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)