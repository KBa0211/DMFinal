# Part 1. Problem Definition and Dataset Description

## 1. Problem Definition

### Problem Statement and Importance
Hotel booking cancellations directly affect revenue management, room inventory planning, and staffing. When a guest cancels close to arrival, hotels risk leaving rooms unsold; conversely, aggressive overbooking without accurate cancellation forecasts leads to guest relocations and reputational damage. Predicting cancellation probability at booking time allows hotel managers to adjust overbooking buffers, set targeted deposit policies, and prioritize proactive guest confirmation.

### Project Objectives
1. Build a reproducible, leakage-free data foundation (`clean_v1`) from raw hotel reservation records.
2. Identify key behavioral, pricing, and channel factors associated with booking cancellations through exploratory data analysis and statistical hypothesis testing.
3. Train, tune, and compare at least four classification models (with class imbalance handling) to predict whether a booking will be canceled (`is_canceled = 1`).
4. Deliver an interpretable final model evaluated once on an untouched test split, along with error analysis and practical recommendations.

### Research Questions
- **RQ1:** Which booking-time factors (such as lead time, average daily rate, market segment, deposit type, and special requests) show the strongest statistical association with cancellation risk?
- **RQ2:** How much do engineered domain features and feature selection improve predictive performance compared to raw cleaned features?
- **RQ3:** Among linear, distance-based, tree-based, and ensemble classifiers, which model achieves the best balance of ROC-AUC, PR-AUC, and F1-score without overfitting, and how well does it generalize across arrival years (2015-2016 vs. 2017)?

### Why This Dataset Is Appropriate
The Hotel Booking Demand dataset contains real-world operational records from two Portuguese hotels (City Hotel and Resort Hotel) covering July 2015 to August 2017. Even after strict deduplication and cleaning, it retains 84,978 valid records and 25 booking-time predictors (exceeding the 40,000-row and 15-feature guidelines), combines numerical and categorical attributes, exhibits realistic class imbalance (27.75% cancellations), and includes real data quality challenges such as duplicates, missing values, extreme outliers, and post-booking target leakage.

## 2. Dataset Description

- **Source:** Antonio, N., de Almeida, A., and Nunes, L. (2019). *Hotel booking demand datasets*, Data in Brief, 22, 41-49.
- **Link:** https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
- **Raw size:** 119,390 records and 32 columns (20 numeric, 12 categorical/string).
- **Cleaned size (`clean_v1`):** 84,978 records and 27 columns in saved CSV files (1 target column `is_canceled`, 1 temporal check column `arrival_date_year`, and 25 model features: 15 numeric and 10 categorical).
- **Target variable:** `is_canceled` (binary: `1` = booking canceled, `0` = booking not canceled).
- **Missing values (raw dataset):**
  - `company`: 112,593 (94.31%)
  - `agent`: 16,340 (13.69%)
  - `country`: 488 (0.41%)
  - `children`: 4 (<0.01%)
- **Class distribution:**
  - Raw dataset: 75,166 not canceled (62.96%) vs. 44,224 canceled (37.04%).
  - Cleaned dataset (`clean_v1`): 61,399 not canceled (72.25%) vs. 23,579 canceled (27.75%).
  - Stratified 70 / 15 / 15 splits: train = 59,484 (27.75% canceled), val = 12,747 (27.75% canceled), test = 12,747 (27.75% canceled).