"""
analysis.py: figures, bootstrap intervals and threshold analysis (Person C).

The functions work on fitted models or their predicted scores and never train a model,
so the same code serves the raw and the engineered feature sets.

Model comparison and threshold selection use validation data. The only use on test data
is the bootstrap interval of the final model's PR-AUC (notebook 04).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from evaluate import evaluate_model, find_best_threshold, get_scores
from modeling_utils import FIGURES_DIR, ensure_results_dirs
from preprocessing import RANDOM_STATE

# Display names for figures and tables
PRETTY = {
    "logreg": "Logistic regression",
    "knn": "KNN",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "hist_gradient_boosting": "Gradient boosting",
}


def _label(name):
    """Return the display name of a model."""
    return PRETTY.get(name, name.replace("_", " "))


def save_figure(fig, filename):
    """Save a figure as PNG under results/figures/ and return its path."""
    ensure_results_dirs()
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# ------------------------------- Figures ------------------------------------
def plot_train_vs_val(tidy, base_rate=None):
    """Plot train and validation PR-AUC for default (left) and tuned (right) models.

    `tidy` has the columns model, version ('default' or 'tuned'), split ('train' or
    'val') and pr_auc.
    """
    order = list(dict.fromkeys(tidy["model"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    x, w = np.arange(len(order)), 0.38
    for ax, version in zip(axes, ["default", "tuned"]):
        d = tidy[tidy["version"] == version]
        train = d[d["split"] == "train"].set_index("model").loc[order, "pr_auc"]
        val = d[d["split"] == "val"].set_index("model").loc[order, "pr_auc"]
        ax.bar_label(ax.bar(x - w / 2, train, w, label="train"), fmt="%.3f", fontsize=7.5)
        ax.bar_label(ax.bar(x + w / 2, val, w, label="validation"), fmt="%.3f", fontsize=7.5)
        if base_rate is not None:
            ax.axhline(base_rate, ls="--", color="grey", lw=1, label="base rate")
        ax.set_xticks(x)
        ax.set_xticklabels([_label(n) for n in order], rotation=20, ha="right")
        ax.set_title(f"{version.capitalize()} models")
        ax.set_ylim(0, 1.08)
    axes[0].set_ylabel("PR-AUC")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Train vs validation PR-AUC (a big gap means overfitting)")
    fig.tight_layout()
    return fig


def plot_curves(models, X, y, kind="pr"):
    """Plot precision-recall ('pr') or ROC ('roc') curves of fitted models on (X, y)."""
    y = np.asarray(y)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, model in models.items():
        s = get_scores(model, X)
        if kind == "pr":
            precision, recall, _ = precision_recall_curve(y, s)
            ax.plot(recall, precision, lw=1.8,
                    label=f"{_label(name)} (AP={average_precision_score(y, s):.3f})")
        else:
            fpr, tpr, _ = roc_curve(y, s)
            ax.plot(fpr, tpr, lw=1.8, label=f"{_label(name)} (AUC={roc_auc_score(y, s):.3f})")
    if kind == "pr":
        ax.axhline(y.mean(), ls="--", color="grey", lw=1, label=f"base rate ({y.mean():.3f})")
        ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (validation)")
    else:
        ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="random guessing")
        ax.set(xlabel="False positive rate", ylabel="True positive rate",
               title="ROC curves (validation)")
    ax.legend(fontsize=8, loc="lower left" if kind == "pr" else "lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ------------------------------- Bootstrap ----------------------------------
def predict_val_scores(models, X):
    """Return predicted cancellation probabilities, one column per model."""
    return pd.DataFrame({name: get_scores(m, X) for name, m in models.items()})


def bootstrap_metric(y_true, scores, metric=average_precision_score, n_boot=1000,
                     seed=RANDOM_STATE):
    """Paired bootstrap: compute `metric` for every model on the same resampled rows.

    Rows are drawn with replacement n_boot times. Using the same rows for all models
    removes the sampling variation they share, so their differences can be compared
    directly. The fixed seed makes the resamples reproducible.

    Returns a DataFrame with n_boot rows and one column per model.
    """
    y = np.asarray(y_true)
    S = scores.to_numpy()
    n = len(y)
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, S.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)          # same rows for all models
        for j in range(S.shape[1]):
            out[b, j] = metric(y[idx], S[idx, j])
    return pd.DataFrame(out, columns=scores.columns)


def bootstrap_summary(y_true, scores, boot, metric=average_precision_score, level=0.95):
    """Return each model's score on the full data and its percentile bootstrap interval."""
    y = np.asarray(y_true)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    point = pd.Series({c: metric(y, scores[c].to_numpy()) for c in scores.columns})
    out = pd.DataFrame({
        "point_estimate": point,
        "ci_low": boot.quantile(lo),
        "ci_high": boot.quantile(hi),
    })
    out["ci_half_width"] = (out["ci_high"] - out["ci_low"]) / 2
    return out.sort_values("point_estimate", ascending=False)


def paired_differences(boot, point, pairs, level=0.95):
    """Bootstrap interval of metric(A) - metric(B) for each pair (A, B).

    If the interval excludes 0, the difference is unlikely to be explained by the
    sampling of the evaluation rows alone.
    """
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    rows = []
    for a, b in pairs:
        d = boot[a] - boot[b]
        ci_low, ci_high = d.quantile(lo), d.quantile(hi)
        if ci_low > 0:
            verdict = f"{_label(a)} better"
        elif ci_high < 0:
            verdict = f"{_label(b)} better"
        else:
            verdict = "no clear difference"
        rows.append({
            "A": a, "B": b,
            "observed_diff": point[a] - point[b],
            "ci_low": ci_low, "ci_high": ci_high,
            "share_A_better": float((d > 0).mean()),
            "verdict": verdict,
        })
    return pd.DataFrame(rows)


# ----------------------------- Thresholds -----------------------------------
def operating_point_table(y_true, scores, recall_targets=(0.70, 0.75, 0.80, 0.85)):
    """Compare decision thresholds: 0.5, the F1-optimal one and one per recall target.

    For each recall target, the highest threshold that still reaches it is used, which
    flags the fewest bookings. Intended for validation data.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    n = len(y)
    _, recall, thresholds = precision_recall_curve(y, s)

    points = [("default 0.5", 0.5), ("F1-optimal", find_best_threshold(y, s)[0])]
    for r in recall_targets:
        ok = np.where(recall[:-1] >= r)[0]           # recall never rises with the threshold
        points.append((f"recall >= {r:.0%}", float(thresholds[ok[-1]])))

    rows = []
    for label, thr in points:
        m = evaluate_model(y, s, thr)
        rows.append({
            "operating_point": label,
            "threshold": thr,
            "recall": m["recall"],
            "precision": m["precision"],
            "f1": m["f1"],
            "flagged_per_1000": 1000 * (m["tp"] + m["fp"]) / n,
            "caught_per_1000": 1000 * m["tp"] / n,
            "missed_per_1000": 1000 * m["fn"] / n,
            "false_alarms_per_1000": 1000 * m["fp"] / n,
        })
    return pd.DataFrame(rows)


def cost_optimal_thresholds(y_true, scores, cost_ratios=(1, 2, 3, 5)):
    """Find the threshold that minimizes the total cost k * FN + FP for each ratio k.

    A false alarm costs 1 unit and a missed cancellation costs k units. The ratios are
    illustrative, not measured hotel costs. Intended for validation data.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    n, n_pos = len(y), int(y.sum())
    n_neg = n - n_pos
    fpr, tpr, thr = roc_curve(y, s)
    fp = fpr * n_neg
    fn = (1 - tpr) * n_pos
    thr = np.where(np.isinf(thr), 1.0, thr)           # first ROC point: no booking is flagged
    rows = []
    for k in cost_ratios:
        best = int(np.argmin(k * fn + fp))
        m = evaluate_model(y, s, float(thr[best]))
        rows.append({
            "cost_ratio (miss : false alarm)": f"{k}:1",
            "threshold": float(thr[best]),
            "recall": m["recall"],
            "precision": m["precision"],
            "missed_per_1000": 1000 * m["fn"] / n,
            "false_alarms_per_1000": 1000 * m["fp"] / n,
            "cost_per_1000": 1000 * (k * m["fn"] + m["fp"]) / n,
        })
    return pd.DataFrame(rows)


def plot_threshold_tradeoff(scores, y_true, title="Threshold trade-off (validation)"):
    """Plot precision, recall and F1 for decision thresholds from 0.05 to 0.95."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    ts = np.linspace(0.05, 0.95, 91)
    prec, rec, f1 = [], [], []
    for t in ts:
        pred = s >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        p = tp / (tp + fp) if tp + fp else np.nan
        r = tp / (tp + fn) if tp + fn else 0.0
        prec.append(p)
        rec.append(r)
        f1.append(2 * p * r / (p + r) if p == p and (p + r) > 0 else np.nan)
    best_thr = find_best_threshold(y, s)[0]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(ts, prec, label="precision")
    ax.plot(ts, rec, label="recall")
    ax.plot(ts, f1, label="F1", ls="--")
    ax.axvline(best_thr, color="grey", ls=":", label=f"F1-optimal threshold ({best_thr:.2f})")
    ax.set(xlabel="Decision threshold", ylabel="Score", title=title, ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig