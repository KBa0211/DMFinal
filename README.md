# Hotel Booking Cancellation Prediction

## Team
- Person A: Көшербай Батырхан Мұхтарұлы (Data Foundation, Preprocessing, Pipeline)
- Person B: Нурмагамбетова Мадина Ануаровна (EDA, Feature Engineering)
- Person C: Абдуллахан Ардак Мырзаханович (Modeling, Evaluation)

## Problem
Hotel booking cancellations cause direct revenue loss and disrupt capacity planning. This project builds a binary classification pipeline to predict whether a booking will be canceled (`is_canceled`) at booking time, supporting overbooking strategies, deposit policies, and risk targeting.

## Dataset
- Source: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
- Raw size: 119,390 rows, 32 columns (cancel rate: 37.04%)
- Cleaned size (`clean_v1`): 84,978 rows, 27 columns in CSV (target `is_canceled`, metadata `arrival_date_year`, and 25 model features: 15 numeric, 10 categorical; cancel rate: 27.75%)
- Stratified splits (70 / 15 / 15, `RANDOM_STATE = 42`): train = 59,484, val = 12,747, test = 12,747

## Results
The final model is histogram-based gradient boosting on the 25 raw features. It was selected from 10 candidates (5 classifiers × 2 feature sets) by validation PR-AUC. The decision threshold (0.375) maximizes F1 on validation, and the test set was used once, for the final model only.

| Data | PR-AUC | ROC-AUC | F1 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.765 | 0.889 | 0.697 | 0.653 | 0.748 |
| **Test** | **0.765** | **0.892** | **0.695** | **0.650** | **0.747** |
| 2017 arrivals (model refit on 2015-2016) | 0.652 | 0.803 | 0.578 | 0.661 | 0.513 |

A random model would score a PR-AUC of about 0.28 on the test set (the cancel rate).

- **RQ1 (cancellation factors):** the strongest are lead time, sales channel (`agent`, `market_segment`), country, deposit type, cancellation history, special requests, and price.
- **RQ2 (feature engineering):** the engineered set has 30 features (25 raw + 10 new - 5 removed). It improves logistic regression by 0.016 PR-AUC but does not improve the other models.
- **RQ3 (best classifier and generalization):** gradient boosting has the best PR-AUC, ROC-AUC, and F1. Performance drops on 2017 arrivals, so a deployed model would need regular retraining.

Full report: [docs/final_report.md](docs/final_report.md)

## Setup
Requires **Python 3.12 or newer** (needed by `numpy==2.5.5` and `scipy==1.18.1`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

To rerun preprocessing, download `hotel_bookings.csv` from Kaggle (link above) and place it into `data/raw/hotel_bookings.csv`. The later steps only need the processed splits, which are already in the repository.

## File Structure
```text
data/raw/                               hotel_bookings.csv (ignored in git)
data/processed/                         train.csv, val.csv, test.csv, data_summary.json

docs/final_report.md                    final project report
docs/part1_problem_and_dataset.md       problem definition, research questions, dataset description
docs/data_dictionary.md                 kept columns, types, target definition, removed leakage columns
docs/preprocessing_log.md               every preprocessing decision with justification and row counts
docs/eda_findings.md                    key EDA conclusions and statistical tests (Person B)
docs/feature_list.md                    engineered, removed, and retained features (Person B)
docs/report_eda_features.md             detailed report sections: EDA, feature engineering (Person B)
docs/report_modeling.md                 detailed report sections: modeling, evaluation (Person C)
docs/error_analysis.md                  missed cancellations and false alarms by segment (Person C)

notebooks/01_preprocessing.ipynb        audit, cleaning, outlier analysis, transformations, splitting
notebooks/02_eda_features.ipynb         EDA, statistical tests, feature engineering and selection, PCA (Person B)
notebooks/03_modeling.ipynb             baselines, class imbalance, tuning, thresholds; raw features (Person C)
notebooks/03_modeling_engineered.ipynb  the same notebook executed on the engineered features (Person C)
notebooks/04_final_evaluation.ipynb     model selection, test evaluation, 2017 check, importance, errors (Person C)

src/preprocessing.py                    cleaning, stratified splitting, load_splits(), build_preprocessor()
src/features.py                         engineered features and selection, build_feature_transformer() (Person B)
src/evaluate.py                         shared metric function and threshold search (Person C)
src/modeling_utils.py                   model pipelines, experiment logging, hyperparameter search (Person C)
src/analysis.py                         curves, bootstrap intervals, operating points, cost thresholds (Person C)

figures/                                EDA and feature engineering figures 01-09 (Person B)
results/                                modeling outputs (Person C); *_raw and *_engineered mark the feature set
results/model_comparison.csv            all 10 tuned candidates
results/final_metrics.json              selected model, parameters, threshold, validation and test metrics
results/temporal_check.json             2015-2016 -> 2017 check
results/feature_importance.csv          permutation importance of the final model
results/figures/                        modeling and evaluation figures

PROJECT_CONTRACT.md                     shared rules, split discipline, drift protocol, handoff order
requirements.txt                        pinned Python dependencies
```

## Exact Run Order
The processed splits, figures, and results are committed, so they can be read without rerunning anything. Rerunning a step overwrites its outputs. Run all commands from the project root.

1. `python src/preprocessing.py` (or run `notebooks/01_preprocessing.ipynb`)
2. `notebooks/02_eda_features.ipynb` (Person B)
3. `notebooks/03_modeling.ipynb` (Person C): uses the raw features by default
4. The same notebook on the engineered features, which writes `notebooks/03_modeling_engineered.ipynb` (Person C):

   ```powershell
   $env:FEATURE_SET="engineered"
   jupyter nbconvert --to notebook --execute notebooks/03_modeling.ipynb --output 03_modeling_engineered.ipynb --ExecutePreprocessor.timeout=-1
   Remove-Item Env:FEATURE_SET
   ```

5. `notebooks/04_final_evaluation.ipynb` (Person C): needs the results of steps 3 and 4
