"""
modeling_utils.py: pipelines, experiments and hyperparameter tuning (Person C).

Sections:
  1. Paths
  2. Data loading
  3. Preprocessing per model family  (linear/distance-based and tree-based)
  4. Pipelines                       (features -> preprocessing -> model)
  5. Models                          (default models and imbalance variants)
  6. Experiment runner               (fit, score on train and validation, log)
  7. Hyperparameter tuning           (randomized search with stratified CV, PR-AUC)
  8. Rebuilding tuned models         (from results/best_params_<feature_set>.json)

Leakage control: feature steps, encoders and scalers are part of each pipeline, so they
are fitted only on the data the model is trained on, including inside every CV fold.
load_data() also loads the test split, but no function here fits or scores on it.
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
from preprocessing import DEFAULT_LOG_COLS, RANDOM_STATE, load_splits


# ============================ 1. PATHS ======================================
# Resolved from this file's location, so the code works from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def ensure_results_dirs():
    """Create results/ and results/figures/ if they do not exist."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================ 2. DATA LOADING ===============================
@dataclass
class Splits:
    """Features and targets of the train, validation and test splits."""
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def load_data():
    """Load the clean_v1 splits without arrival_date_year, which is not a feature."""
    return Splits(*load_splits(PROCESSED_DIR, drop_year=True))


def load_years(split):
    """Return the arrival year of each row in 'train', 'val' or 'test' (same order as X).

    The year is metadata for temporal analysis and is never used as a feature.
    """
    return pd.read_csv(PROCESSED_DIR / f"{split}.csv", usecols=["arrival_date_year"])["arrival_date_year"]


def load_summary():
    """Load data_summary.json, the reference for row counts and class rates."""
    with open(PROCESSED_DIR / "data_summary.json", encoding="utf-8") as f:
        return json.load(f)


# ======================= 3. PREPROCESSING PER FAMILY =========================
CAT_DTYPES = ["object", "category", "string"]

# Right-skewed numeric columns that are log-transformed before scaling (linear family
# only): the preprocessing defaults plus three engineered features. Columns missing from
# the current feature set are ignored.
LOG_COLS = tuple(DEFAULT_LOG_COLS) + ("total_nights", "stay_value", "adr_per_person")


# Column selectors are evaluated when the pipeline is fitted, so the same preprocessing
# code works for both the raw and the engineered features.
def _cat_cols(X):
    return X.select_dtypes(include=CAT_DTYPES).columns.tolist()


def _num_cols(X):
    return X.select_dtypes(exclude=CAT_DTYPES).columns.tolist()


def _log_cols(X):
    return [c for c in _num_cols(X) if c in LOG_COLS]


def _plain_num_cols(X):
    return [c for c in _num_cols(X) if c not in LOG_COLS]


def make_linear_preprocessor():
    """Preprocessing for logistic regression and KNN: one-hot encoding, log1p, scaling.

    Scaling keeps features with large ranges from dominating KNN distances and the
    regularization of logistic regression. Categories unseen in training are encoded
    as all zeros.
    """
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
    """Preprocessing for tree-based models: ordinal encoding, no scaling.

    Tree splits depend only on the order of values, so scaling is unnecessary. The
    integer codes impose an arbitrary category order, which trees can handle with
    repeated splits. Categories unseen in training are encoded as -1.
    """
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
    """Return the first pipeline step.

    raw:        the clean_v1 columns, unchanged (25 features).
    engineered: the transformer from src/features.py (30 features).
    """
    if feature_set == "raw":
        return FunctionTransformer(feature_names_out="one-to-one")
    if feature_set == "engineered":
        from features import build_feature_transformer
        return build_feature_transformer()
    raise ValueError(f"Unknown feature_set: {feature_set!r}")


def make_pipeline(model, family, feature_set="raw"):
    """Build the pipeline: feature step -> preprocessing for the model family -> model."""
    return Pipeline([
        ("features", feature_step(feature_set)),
        ("prep", PREPROCESSORS[family]()),
        ("model", model),
    ])


def get_feature_names(fitted_pipe):
    """Return the column names after preprocessing."""
    return list(fitted_pipe.named_steps["prep"].get_feature_names_out())


# ============================== 5. MODELS ====================================
def default_models():
    """Return the untuned baseline models, as new objects on every call.

    Settings are scikit-learn defaults except for max_iter (logistic regression),
    n_neighbors (KNN) and n_estimators (random forest). train_eval_rows limits the
    training rows used for scoring, because KNN prediction is slow on the full set.
    """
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
    """Return the three baseline models used in the class imbalance comparison.

    class_weight="balanced" weights classes inversely to their frequency, so errors on
    canceled bookings cost more during training.
    """
    models = default_models()
    return {
        name: {**models[name], "model": models[name]["model"].set_params(class_weight=class_weight)}
        for name in IMBALANCE_MODELS
    }


def undersample_train(splits, random_state=RANDOM_STATE):
    """Balance the training set 50/50 by randomly dropping non-canceled bookings.

    Validation and test keep the original class distribution.
    """
    y = splits.y_train
    pos_idx = y[y == 1].index
    neg_idx = y[y == 0].sample(len(pos_idx), random_state=random_state).index
    keep = pos_idx.union(neg_idx)
    return replace(splits, X_train=splits.X_train.loc[keep], y_train=splits.y_train.loc[keep])


# ========================= 6. EXPERIMENT RUNNER ==============================
def _train_eval_data(splits, train_eval_rows=None):
    """Return the training rows used for scoring: all rows or a fixed random sample."""
    X_tr, y_tr = splits.X_train, splits.y_train
    if train_eval_rows and train_eval_rows < len(X_tr):
        idx = X_tr.sample(train_eval_rows, random_state=RANDOM_STATE).index
        X_tr, y_tr = X_tr.loc[idx], y_tr.loc[idx]
    return X_tr, y_tr


def log_fitted(name, pipe, splits, family, feature_set="raw", imbalance="none",
               threshold=0.5, notes="", fit_seconds=None, log=None, train_eval_rows=None):
    """Score a fitted pipeline on train and validation and append the rows to `log`."""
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
    """Fit one model, log its train and validation metrics, and return the pipeline.

    fit_splits is optional alternative training data (e.g. undersampled). Scoring always
    uses the original `splits`, so results stay comparable between strategies.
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
    """Choose the F1-optimal threshold on validation and log the metrics at it.

    Validation scores at this threshold are slightly optimistic, because the threshold
    was chosen on the same data.
    """
    thr, _ = find_best_threshold(splits.y_val, get_scores(pipe, splits.X_val))
    log_fitted(name, pipe, splits, family, feature_set=feature_set,
               imbalance=f"{imbalance}+tuned_thr", threshold=thr,
               notes=f"threshold tuned on val: {thr:.3f}", log=log,
               train_eval_rows=train_eval_rows)
    return thr


def save_log(log, filename):
    """Convert the logged rows to a DataFrame and save it under results/."""
    ensure_results_dirs()
    df = pd.DataFrame(log)
    df.to_csv(RESULTS_DIR / filename, index=False)
    return df


# ============================ 7. HYPERPARAMETER TUNING =======================
def search_spaces():
    """Return each model with the hyperparameter ranges for the randomized search.

    The prefix 'model__' refers to the last pipeline step. Random forest and KNN use
    n_jobs=1 because the search itself runs in parallel.

    For gradient boosting, max_iter is an upper limit: scikit-learn enables early
    stopping by default above 10,000 training rows. It holds out 10% of the training
    data and stops when the loss on that part no longer improves.
    """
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
    """Tune one model by randomized search with stratified CV on the training set.

    Trials are ranked by mean PR-AUC, and the best setting is refitted on the full
    training set. return_train_score=False skips scoring the training folds, which is
    slow for KNN. Returns the fitted search and its run time in seconds.
    """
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
    """Return one row per trial, best first: CV score, spread, train-CV gap, settings."""
    df = pd.DataFrame(search.cv_results_)
    if "mean_train_score" not in df.columns:   # KNN: searched without train scores
        df["mean_train_score"] = np.nan
    param_cols = [c for c in df.columns if c.startswith("param_")]
    out = df[["rank_test_score", "mean_test_score", "std_test_score",
              "mean_train_score", "mean_fit_time"] + param_cols].copy()
    out["cv_gap"] = out["mean_train_score"] - out["mean_test_score"]
    out.columns = [c.replace("param_model__", "") for c in out.columns]
    return out.sort_values("rank_test_score").reset_index(drop=True)


def params_to_builtin(params):
    """Convert parameters to plain Python values so they can be saved as JSON."""
    return {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
            for k, v in params.items()}


# ======================== 8. REBUILDING TUNED MODELS =========================
def load_best_params(feature_set="raw"):
    """Load the tuned parameters saved by notebook 03."""
    with open(RESULTS_DIR / f"best_params_{feature_set}.json", encoding="utf-8") as f:
        return json.load(f)


def build_tuned_pipeline(name, X, y, feature_set="raw", best_params=None):
    """Build a model with its tuned parameters and fit it on (X, y), without a new search.

    Fitting on the training split reproduces the tuned model from notebook 03, because
    the seed is fixed. The temporal check uses the same parameters on 2015-2016 bookings.
    """
    if best_params is None:
        best_params = load_best_params(feature_set)["best_params"][name]
    spec = search_spaces()[name]
    pipe = make_pipeline(spec["model"], spec["family"], feature_set)
    pipe.set_params(**{f"model__{k}": v for k, v in best_params.items()})
    if "n_jobs" in pipe.named_steps["model"].get_params():
        pipe.set_params(model__n_jobs=-1)   # affects speed only
    return pipe.fit(X, y)
