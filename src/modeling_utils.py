"""
modeling_utils.py: shared plumbing for the modeling work (Person C).

Sections:
  1. Paths                     (computed from this file's location, not the working dir)
  2. Data loading              (A's splits, bundled in one object)
  3. Preprocessing per family  ("linear" vs "tree")
  4. Pipelines                 (features -> preprocessing -> model)
  5. Models                    (default models, imbalance variants, all random_state=42)
  6. Experiment runner         (fit, score on train and val, log one table)
  7. Hyperparameter tuning     (randomized search, stratified CV on train, PR-AUC)
  8. Rebuilding tuned models   (from results/best_params_<feature_set>.json)

Everything is fit on TRAIN only. Nothing in this module touches the test set.
"""
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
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

# Skewed numeric columns that get log1p before scaling (linear family only).
# A's defaults plus B's skewed engineered features (docs/feature_list.md, "Notes for
# Person C"). Columns that are not present (e.g. in the raw run) are simply skipped.
LOG_COLS = tuple(DEFAULT_LOG_COLS) + ("total_nights", "stay_value", "adr_per_person")


# Column selectors: functions evaluated at fit time, so the same code works for
# the raw features and for B's engineered features.
def _cat_cols(X):
    return X.select_dtypes(include=CAT_DTYPES).columns.tolist()


def _num_cols(X):
    return X.select_dtypes(exclude=CAT_DTYPES).columns.tolist()


def _log_cols(X):
    return [c for c in _num_cols(X) if c in LOG_COLS]


def _plain_num_cols(X):
    return [c for c in _num_cols(X) if c not in LOG_COLS]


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
    engineered -> B's transformer (src/features.py): stateless, returns a DataFrame."""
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


# ============================== 5. MODELS ====================================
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


IMBALANCE_MODELS = ("logreg", "random_forest", "hist_gradient_boosting")


def imbalance_models(class_weight=None):
    """The three default models used for the imbalance comparison (fresh objects each call).
    class_weight="balanced" makes mistakes on the minority class cost more."""
    models = default_models()
    return {
        name: {**models[name], "model": models[name]["model"].set_params(class_weight=class_weight)}
        for name in IMBALANCE_MODELS
    }


def undersample_train(splits, random_state=RANDOM_STATE):
    """Keep ALL canceled rows and randomly drop non-canceled rows until the classes
    are 50/50. Applied to TRAIN only; val and test are never resampled."""
    y = splits.y_train
    pos_idx = y[y == 1].index
    neg_idx = y[y == 0].sample(len(pos_idx), random_state=random_state).index
    keep = pos_idx.union(neg_idx)
    return replace(splits, X_train=splits.X_train.loc[keep], y_train=splits.y_train.loc[keep])


# ========================= 6. EXPERIMENT RUNNER ==============================
def _train_eval_data(splits, train_eval_rows=None):
    """Train data used for scoring: all of it, or a fixed random sample (for slow models)."""
    X_tr, y_tr = splits.X_train, splits.y_train
    if train_eval_rows and train_eval_rows < len(X_tr):
        idx = X_tr.sample(train_eval_rows, random_state=RANDOM_STATE).index
        X_tr, y_tr = X_tr.loc[idx], y_tr.loc[idx]
    return X_tr, y_tr


def log_fitted(name, pipe, splits, family, feature_set="raw", imbalance="none",
               threshold=0.5, notes="", fit_seconds=None, log=None, train_eval_rows=None):
    """Score an ALREADY fitted pipeline on train and val and append rows to `log`."""
    X_tr, y_tr = _train_eval_data(splits, train_eval_rows)
    rows = []
    for split, X, y in [("train", X_tr, y_tr), ("val", splits.X_val, splits.y_val)]:
        metrics = evaluate_pipeline(pipe, X, y, threshold)
        rows.append(metrics_to_row(
            name, split, metrics, family=family, feature_set=feature_set,
            imbalance=imbalance, fit_seconds=fit_seconds, notes=notes,
        ))
    if log is not None:
        log.extend(rows)
    return rows


def run_experiment(name, family, model, splits, feature_set="raw", threshold=0.5,
                   imbalance="none", train_eval_rows=None, notes="", log=None,
                   fit_splits=None):
    """Fit one model, score it on train and val, append rows to `log`, return the pipeline.

    fit_splits: optional alternative training data (e.g. undersampled). The model is
    FIT on it, but always SCORED on the original `splits`, so numbers stay comparable.
    """
    pipe = make_pipeline(model, family, feature_set)
    fit_data = fit_splits if fit_splits is not None else splits

    start = time.perf_counter()
    pipe.fit(fit_data.X_train, fit_data.y_train)
    fit_seconds = round(time.perf_counter() - start, 2)

    log_fitted(name, pipe, splits, family, feature_set=feature_set, imbalance=imbalance,
               threshold=threshold, notes=notes, fit_seconds=fit_seconds, log=log,
               train_eval_rows=train_eval_rows)
    return pipe


def add_tuned_threshold_rows(name, pipe, splits, family, feature_set, imbalance, log,
                             train_eval_rows=None):
    """Pick the F1-optimal threshold on VALIDATION, then log train/val rows at it."""
    thr, _ = find_best_threshold(splits.y_val, get_scores(pipe, splits.X_val))
    log_fitted(name, pipe, splits, family, feature_set=feature_set,
               imbalance=f"{imbalance}+tuned_thr", threshold=thr,
               notes=f"threshold tuned on val: {thr:.3f}", log=log,
               train_eval_rows=train_eval_rows)
    return thr


def save_log(log, filename):
    """Turn the list of rows into a DataFrame and save it under results/."""
    ensure_results_dirs()
    df = pd.DataFrame(log)
    df.to_csv(RESULTS_DIR / filename, index=False)
    return df


# ============================ 7. HYPERPARAMETER TUNING =======================
def search_spaces():
    """Models and the ranges of hyperparameters to search.
    'model__<name>' targets the final step of the pipeline. Fresh objects each call.
    RandomForest and KNN use n_jobs=1 inside because the search itself runs in parallel."""
    return {
        "hist_gradient_boosting": {
            "family": "tree",
            "model": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            "params": {
                "model__learning_rate": loguniform(0.02, 0.3),
                "model__max_iter": randint(150, 600),
                "model__max_leaf_nodes": randint(15, 80),
                "model__min_samples_leaf": randint(10, 100),
                "model__l2_regularization": loguniform(1e-3, 10),
            },
        },
        "random_forest": {
            "family": "tree",
            "model": RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=RANDOM_STATE),
            "params": {
                "model__n_estimators": [150, 250, 350],
                "model__max_depth": [10, 14, 18, 24, None],
                "model__min_samples_leaf": [1, 3, 5, 10, 20, 40],
                "model__max_features": ["sqrt", 0.3, 0.5],
            },
        },
        "logreg": {
            "family": "linear",
            "model": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "params": {"model__C": loguniform(1e-3, 1e2)},
        },
        "decision_tree": {
            "family": "tree",
            "model": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "params": {
                "model__max_depth": [3, 4, 5, 6, 8, 10, 12, 15, 20, None],
                "model__min_samples_leaf": [1, 5, 10, 20, 50, 100, 200, 300, 500, 800],
                "model__criterion": ["gini", "entropy"],
                "model__max_features": [None, "sqrt", 0.5],
            },
        },
        "knn": {
            "family": "linear",
            "model": KNeighborsClassifier(n_jobs=1),
            "params": {
                "model__n_neighbors": randint(5, 101),
                "model__weights": ["uniform", "distance"],
            },
        },
    }


def tune_model(name, splits, feature_set="raw", n_iter=25, cv_folds=5, n_jobs=-1,
               verbose=1, return_train_score=True):
    """Randomized search with stratified CV on the TRAIN set only, scored by PR-AUC.
    return_train_score=False skips scoring each fold's training part (needed for KNN,
    where it would be very slow). Returns (fitted_search, seconds)."""
    spec = search_spaces()[name]
    pipe = make_pipeline(spec["model"], spec["family"], feature_set)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        pipe, param_distributions=spec["params"], n_iter=n_iter,
        scoring="average_precision", cv=cv, n_jobs=n_jobs, refit=True,
        random_state=RANDOM_STATE, return_train_score=return_train_score, verbose=verbose,
    )
    start = time.perf_counter()
    search.fit(splits.X_train, splits.y_train)
    return search, round(time.perf_counter() - start, 1)


def cv_results_table(search):
    """One row per trial, best first: CV score, its spread, train-vs-CV gap, settings."""
    df = pd.DataFrame(search.cv_results_)
    if "mean_train_score" not in df.columns:   # search ran without train scores (KNN)
        df["mean_train_score"] = np.nan
    param_cols = [c for c in df.columns if c.startswith("param_")]
    out = df[["rank_test_score", "mean_test_score", "std_test_score",
              "mean_train_score", "mean_fit_time"] + param_cols].copy()
    out["cv_gap"] = out["mean_train_score"] - out["mean_test_score"]
    out.columns = [c.replace("param_model__", "") for c in out.columns]
    return out.sort_values("rank_test_score").reset_index(drop=True)


def params_to_builtin(params):
    """Best params as plain Python values (so they can be saved as JSON)."""
    return {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
            for k, v in params.items()}


# ======================== 8. REBUILDING TUNED MODELS =========================
def load_best_params(feature_set="raw"):
    """results/best_params_<feature_set>.json, written by the tuning section of 03."""
    with open(RESULTS_DIR / f"best_params_{feature_set}.json", encoding="utf-8") as f:
        return json.load(f)


def build_tuned_pipeline(name, X, y, feature_set="raw", best_params=None):
    """Rebuild a tuned model from its saved best params and fit it on (X, y).
    Pass splits.X_train / splits.y_train to get the same model as the search's
    best_estimator_ (fixed seed) without re-running the search. Other data (e.g. the
    2015-2016 bookings of the temporal check) refits the same architecture and params.
    n_jobs only changes speed, not results."""
    if best_params is None:
        best_params = load_best_params(feature_set)["best_params"][name]
    spec = search_spaces()[name]
    pipe = make_pipeline(spec["model"], spec["family"], feature_set)
    pipe.set_params(**{f"model__{k}": v for k, v in best_params.items()})
    if "n_jobs" in pipe.named_steps["model"].get_params():
        pipe.set_params(model__n_jobs=-1)
    return pipe.fit(X, y)
