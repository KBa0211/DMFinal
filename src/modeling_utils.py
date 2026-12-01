"""
modeling_utils.py: shared plumbing for the modeling work (Person C).

Sections:
  1. Paths                     (computed from this file's location, not the working dir)
  2. Data loading              (A's splits, bundled in one object)
  3. Preprocessing per family  ("linear" vs "tree")
  4. Pipelines                 (features -> preprocessing -> model)
  5. Default models            (baseline + 5 classifiers, all random_state=42)
  6. Experiment runner         (fit, score on train and val, log one table)

Everything is fit on TRAIN only. The runner never touches the test set.
"""
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier

from evaluate import evaluate_pipeline, find_best_threshold, get_scores, metrics_to_row
from preprocessing import DEFAULT_LOG_COLS, RANDOM_STATE, load_splits  # A's code and constants


# ============================ 1. PATHS ======================================
# This file is DMFinal/src/modeling_utils.py -> project root is one level up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def ensure_results_dirs():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================ 2. DATA LOADING ===============================
@dataclass
class Splits:
    """The six objects from A's split, kept together so nothing gets mixed up."""
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def load_data():
    """A's clean_v1 splits (arrival_date_year is dropped from the features)."""
    return Splits(*load_splits(PROCESSED_DIR, drop_year=True))


def load_years(split):
    """Arrival year for each row of 'train', 'val' or 'test' (same row order as X).
    Used for the 2015-2016 vs 2017 check (RQ3), never as a feature."""
    return pd.read_csv(PROCESSED_DIR / f"{split}.csv", usecols=["arrival_date_year"])["arrival_date_year"]


def load_summary():
    """A's data_summary.json (source of truth for row counts and class rates)."""
    with open(PROCESSED_DIR / "data_summary.json", encoding="utf-8") as f:
        return json.load(f)


# ======================= 3. PREPROCESSING PER FAMILY =========================
CAT_DTYPES = ["object", "category", "string"]


# Column selectors: functions evaluated at fit time, so the same code works for
# the raw features now and for B's engineered features later.
def _cat_cols(X):
    return X.select_dtypes(include=CAT_DTYPES).columns.tolist()


def _num_cols(X):
    return X.select_dtypes(exclude=CAT_DTYPES).columns.tolist()


def _log_cols(X):
    return [c for c in _num_cols(X) if c in DEFAULT_LOG_COLS]


def _plain_num_cols(X):
    return [c for c in _num_cols(X) if c not in DEFAULT_LOG_COLS]


def make_linear_preprocessor():
    """For Logistic Regression, KNN, LinearSVC: one-hot + log1p + scaling."""
    log_pipe = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), _cat_cols),
            ("log", log_pipe, _log_cols),
            ("num", StandardScaler(), _plain_num_cols),
        ],
        verbose_feature_names_out=False,
    )


def make_tree_preprocessor():
    """For Decision Tree, Random Forest, boosting: integer codes, no scaling."""
    return ColumnTransformer(
        [
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), _cat_cols),
            ("num", "passthrough", _num_cols),
        ],
        verbose_feature_names_out=False,
    )


PREPROCESSORS = {"linear": make_linear_preprocessor, "tree": make_tree_preprocessor}


# ============================ 4. PIPELINES ==================================
def feature_step(feature_set="raw"):
    """First pipeline step.
    raw        -> identity (A's clean_v1 columns).
    engineered -> B's transformer. Agreement with B: features.py must expose
                  build_feature_transformer(), an sklearn transformer (fit on
                  train only) that returns a DataFrame (set_output("pandas"))."""
    if feature_set == "raw":
        return FunctionTransformer(feature_names_out="one-to-one")
    if feature_set == "engineered":
        from features import build_feature_transformer  # B's deliverable
        return build_feature_transformer()
    raise ValueError(f"Unknown feature_set: {feature_set!r}")


def make_pipeline(model, family, feature_set="raw"):
    """features -> family-specific preprocessing -> model."""
    return Pipeline([
        ("features", feature_step(feature_set)),
        ("prep", PREPROCESSORS[family]()),
        ("model", model),
    ])


def get_feature_names(fitted_pipe):
    """Column names after preprocessing (needed later for feature importance)."""
    return list(fitted_pipe.named_steps["prep"].get_feature_names_out())


# ========================== 5. DEFAULT MODELS ================================
def default_models():
    """Fresh, untuned models with default-ish settings. Returns a new set of
    estimator objects on every call, so runs never share fitted state.
    train_eval_rows: score on a fixed sample of train (KNN is slow to score on 60k rows)."""
    return {
        "dummy_prior": {
            "family": "linear",
            "model": DummyClassifier(strategy="prior", random_state=RANDOM_STATE),
        },
        "logreg": {
            "family": "linear",
            "model": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        },
        "knn": {
            "family": "linear",
            "model": KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
            "train_eval_rows": 10_000,
        },
        "decision_tree": {
            "family": "tree",
            "model": DecisionTreeClassifier(random_state=RANDOM_STATE),
        },
        "random_forest": {
            "family": "tree",
            "model": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE),
        },
        "hist_gradient_boosting": {
            "family": "tree",
            "model": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        },
    }


# ========================= 6. EXPERIMENT RUNNER ==============================
def run_experiment(name, family, model, splits, feature_set="raw", threshold=0.5,
                   imbalance="none", train_eval_rows=None, notes="", log=None,
                   fit_splits=None):
    """Fit one model, score on train and val, append rows to `log`.

    fit_splits: optional alternative training data (e.g. undersampled). The model is
    FIT on it, but always SCORED on the original `splits`, so numbers stay comparable.
    Never touches splits.X_test.
    """
    pipe = make_pipeline(model, family, feature_set)
    fit_data = fit_splits if fit_splits is not None else splits

    start = time.perf_counter()
    pipe.fit(fit_data.X_train, fit_data.y_train)
    fit_seconds = round(time.perf_counter() - start, 2)

    X_tr, y_tr = splits.X_train, splits.y_train
    if train_eval_rows and train_eval_rows < len(X_tr):
        idx = X_tr.sample(train_eval_rows, random_state=RANDOM_STATE).index
        X_tr, y_tr = X_tr.loc[idx], y_tr.loc[idx]

    rows = []
    for split, X, y in [("train", X_tr, y_tr), ("val", splits.X_val, splits.y_val)]:
        metrics = evaluate_pipeline(pipe, X, y, threshold)
        rows.append(metrics_to_row(
            name, split, metrics, family=family, feature_set=feature_set,
            imbalance=imbalance, fit_seconds=fit_seconds, notes=notes,
        ))
    if log is not None:
        log.extend(rows)
    return pipe

def imbalance_models(class_weight=None):
    """The three models used for the imbalance comparison (fresh objects each call).
    class_weight="balanced" makes mistakes on the minority class cost more."""
    return {
        "logreg": {"family": "linear",
                   "model": LogisticRegression(max_iter=1000, class_weight=class_weight,
                                               random_state=RANDOM_STATE)},
        "random_forest": {"family": "tree",
                          "model": RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                                          class_weight=class_weight,
                                                          random_state=RANDOM_STATE)},
        "hist_gradient_boosting": {"family": "tree",
                                   "model": HistGradientBoostingClassifier(
                                       class_weight=class_weight, random_state=RANDOM_STATE)},
    }


def undersample_train(splits, random_state=RANDOM_STATE):
    """Keep ALL canceled rows and randomly drop non-canceled rows until the classes
    are 50/50. Applied to TRAIN only; val and test are never resampled."""
    y = splits.y_train
    pos_idx = y[y == 1].index
    neg_idx = y[y == 0].sample(len(pos_idx), random_state=random_state).index
    keep = pos_idx.union(neg_idx)
    return replace(splits, X_train=splits.X_train.loc[keep], y_train=splits.y_train.loc[keep])


def add_tuned_threshold_rows(name, pipe, splits, family, feature_set, imbalance, log):
    """Pick the F1-optimal threshold on VALIDATION, then log train/val rows at it."""
    thr, _ = find_best_threshold(splits.y_val, get_scores(pipe, splits.X_val))
    for split, X, y in [("train", splits.X_train, splits.y_train),
                        ("val", splits.X_val, splits.y_val)]:
        metrics = evaluate_pipeline(pipe, X, y, thr)
        log.append(metrics_to_row(
            name, split, metrics, family=family, feature_set=feature_set,
            imbalance=f"{imbalance}+tuned_thr", fit_seconds=None,
            notes=f"threshold tuned on val: {thr:.3f}",
        ))
    return thr


def save_log(log, filename):
    """Turn the list of rows into a DataFrame and save it under results/."""
    ensure_results_dirs()
    df = pd.DataFrame(log)
    df.to_csv(RESULTS_DIR / filename, index=False)
    return df