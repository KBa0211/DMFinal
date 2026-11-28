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

## Setup
Requires **Python 3.11 or newer** (`pandas==3.1.1`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download `hotel_bookings.csv` from Kaggle (link above) and place it into `data/raw/hotel_bookings.csv`.

## File Structure
```text
data/raw/                          hotel_bookings.csv (ignored in git)
data/processed/                    train.csv, val.csv, test.csv, data_summary.json
docs/data_dictionary.md            kept columns, types, target definition, removed leakage columns
docs/preprocessing_log.md          every preprocessing decision with justification and row counts
docs/part1_problem_and_dataset.md  problem definition, research questions, dataset description
notebooks/01_preprocessing.ipynb   audit, cleaning, outlier analysis, transformations, splitting
notebooks/02_eda_features.ipynb    EDA, statistical tests, feature engineering (Person B)
notebooks/03_modeling.ipynb        modeling, tuning, evaluation (Person C)
src/preprocessing.py               cleaning, stratified splitting, load_splits(), build_preprocessor()
PROJECT_CONTRACT.md                shared rules, split discipline, drift protocol, handoff order
requirements.txt                   pinned Python dependencies
```

## Exact Run Order
1. `python src/preprocessing.py` (or run `notebooks/01_preprocessing.ipynb`)
2. `notebooks/02_eda_features.ipynb` (Person B)
3. `notebooks/03_modeling.ipynb` (Person C)