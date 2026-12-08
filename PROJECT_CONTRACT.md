# Project Contract (`clean_v1`)

## Project Scope (Step 0 Alignment)
- **Task type:** Binary classification.
- **Target variable:** `is_canceled` (`1` = booking canceled, `0` = not canceled).
- **Evaluation metrics:** PR-AUC is the main metric and is used for tuning and model selection. ROC-AUC is also reported, alongside F1-score, Precision, Recall, and Confusion Matrix (threshold-dependent).
- **Split strategy:** Stratified 70 / 15 / 15 (`train = 59,484`, `val = 12,747`, `test = 12,747`, `RANDOM_STATE = 42`, cancel rate `27.75%`).
- **Research questions:** Defined in `docs/part1_problem_and_dataset.md` (RQ1-RQ3).
- **Booking-time assumption note:** `total_of_special_requests` and `adr` are retained because we assume they are known at booking time. Either may be updated later, which is noted in the Limitations section of `docs/final_report.md`.

## Frozen Data and Shared Rules
1. **Current frozen dataset version:** `clean_v1` (`data/processed/train.csv`, `val.csv`, `test.csv`, `data_summary.json`).
2. **Single source of truth for numbers:** Every dataset count, missing percentage, and split statistic in notebooks, slides, and the report must come from `data/processed/data_summary.json` (never typed from memory).
3. **File ownership:** No one edits another teammate's files directly. If a change is needed in `src/preprocessing.py` or `clean_v1`, notify Role A so a versioned update (`clean_v2`) can be announced in the group chat.
4. **Strict split discipline:**
   - **B (EDA and Feature Engineering):** Run all exploratory charts, statistical tests, feature selection, and PCA checks strictly on `train` only.
   - **C (Modeling and Evaluation):** Train and tune models using `train` (with `StratifiedKFold` CV) plus `val` for model selection and threshold tuning. Evaluate on `test` **once** at the very end for the final selected model only.
5. **Reproducibility:** Always use `RANDOM_STATE = 42` imported from `src.preprocessing`.

## How B and C Must Load the Data

Always load splits via `src/preprocessing.py` so string dtypes (`agent`, `country`) are preserved and `arrival_date_year` is excluded by default:

```python
from src.preprocessing import (
    DEFAULT_LOG_COLS,
    RANDOM_STATE,
    build_preprocessor,
    load_splits,
)

X_train, X_val, X_test, y_train, y_val, y_test = load_splits("data/processed")
```

For models sensitive to feature scale and skewness (Logistic Regression, KNN, PCA), place `build_preprocessor()` inside a scikit-learn `Pipeline` so fitting happens strictly inside training folds:

```python
preprocessor = build_preprocessor(
    X_train,
    scale_numeric=True,
    log_cols=DEFAULT_LOG_COLS,
)
```

The Logistic Regression and KNN models in notebooks 03 and 04 use `make_linear_preprocessor()` from `src/modeling_utils.py`. It applies the same steps and also log-transforms three engineered features (`total_nights`, `stay_value`, `adr_per_person`).

Tree-based models (Decision Tree, Random Forest, Gradient Boosting) use `make_tree_preprocessor()` from `src/modeling_utils.py`: ordinal encoding, no scaling, no log transform.

## Temporal Drift Check Protocol (Secondary Robustness Experiment)
To test chronological generalization without violating the "test set once" rule:
1. Complete all model selection, tuning, and final test evaluation on the primary 70 / 15 / 15 stratified split **first**.
2. Afterward, run a separate robustness check by loading `load_splits("data/processed", drop_year=False)`, combining the partitions, splitting chronologically into **train = 2015-2016** and **eval = 2017**, and immediately dropping `arrival_date_year` from `X` before fitting.
3. Refit only the already-selected final model architecture (no re-tuning) and report the 2017 metrics explicitly as a secondary temporal generalization check.

## Team Handoff Order
1. **A -> B and C (done):** `train.csv`, `val.csv`, `test.csv`, `data_summary.json`, `src/preprocessing.py`, `notebooks/01_preprocessing.ipynb`, `docs/data_dictionary.md`, `docs/preprocessing_log.md`, `docs/part1_problem_and_dataset.md`.
2. **B -> C and A (done):** `src/features.py`, `notebooks/02_eda_features.ipynb`, `docs/feature_list.md`, `docs/eda_findings.md`, `docs/report_eda_features.md`, `figures/`.
3. **C -> A and B (done):** `src/evaluate.py`, `src/modeling_utils.py`, `src/analysis.py`, `notebooks/03_modeling.ipynb`, `notebooks/03_modeling_engineered.ipynb`, `notebooks/04_final_evaluation.ipynb`, `results/` (including `model_comparison.csv`, `final_metrics.json`, `temporal_check.json`, `feature_importance.csv`), `docs/error_analysis.md`, `docs/report_modeling.md`.
4. **Everyone -> A (done):** `docs/final_report.md` and `README.md`.