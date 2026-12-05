# Feature List (Person B, built on `clean_v1`)

Implemented in `src/features.py`. Analysis behind every decision: `notebooks/02_eda_features.ipynb` (train split only).

## How Person C uses it

```python
from modeling_utils import make_pipeline          # Person C
pipe = make_pipeline(model, family, feature_set="engineered")
# feature_step("engineered") calls features.build_feature_transformer()
```

- `build_feature_transformer()` returns an sklearn transformer that outputs a pandas DataFrame.
- It is **stateless** (every new feature is computed from the row itself), so fitting inside CV folds cannot leak information.
- Options for ablation: `build_feature_transformer(drop_cols=[])` keeps all columns (no selection); `build_feature_transformer(add_features=False)` applies selection only.
- Result: **25 input features → 30 output features** (25 + 10 engineered − 5 removed): 20 numeric, 10 categorical.

## Engineered Features (10)

| Feature | Type | Formula | Rationale | Evidence (train) |
| :--- | :--- | :--- | :--- | :--- |
| `total_nights` | int | `stays_in_weekend_nights + stays_in_week_nights` | Full length of stay | MI 0.0106 |
| `total_guests` | int | `adults + children + babies` | Party size | MI 0.0058 |
| `has_kids` | binary | `children + babies > 0` | Family trips | cancel rate 34.3% vs 27.0% |
| `adr_per_person` | float | `adr / total_guests` | Price comparable across party sizes | MI 0.0327 (5th overall) |
| `stay_value` | float | `adr * total_nights` | Estimated booking value (EUR) | **MI 0.0432 — highest of all features** |
| `weekend_share` | float | `weekend nights / total_nights` (0 if no nights) | Leisure vs business trip | MI 0.0030 |
| `prev_cancel_ratio` | float | `previous_cancellations / (previous_cancellations + previous_bookings_not_canceled)` (0 if no history) | Normalised personal cancel history | ratio = 1 → 97.7% cancel (n = 736) |
| `has_special_request` | binary | `total_of_special_requests > 0` | Commitment signal | 22.0% vs 33.6% |
| `is_last_minute` | binary | `lead_time <= 7` | Last-minute bookings rarely cancel | 8.6% vs 32.9% |
| `arrival_season` | categorical | month → Winter / Spring / Summer / Autumn | Coarser, less noisy seasonality | MI 0.0027 (similar to month, 0.0036, with 4 instead of 12 levels) |

## Removed Features (5) — Feature Selection

Selection criteria: low mutual information with the target **and** information already covered by a kept feature (redundancy from Spearman / Cramér's V).

| Feature | Reason | Covered by |
| :--- | :--- | :--- |
| `arrival_date_week_number` | Spearman 0.995 with month number; ANOVA p = 0.45 (no relation to target) | `arrival_date_month`, `arrival_season` |
| `arrival_date_day_of_month` | ANOVA p = 0.16, Mann–Whitney p = 0.17, MI 0.0016 | — (no signal) |
| `distribution_channel` | Cramér's V = 0.65 with `market_segment` | `market_segment` |
| `babies` | 98.9% zeros, MI 0.0003 | `total_guests`, `has_kids` |
| `stays_in_weekend_nights` | Fully reconstructable from the kept features | `total_nights`, `weekend_share` |

## Retained Original Features (20)

`hotel`, `lead_time`, `arrival_date_month`, `stays_in_week_nights`, `adults`, `children`, `meal`, `country`, `market_segment`, `is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled`, `reserved_room_type`, `deposit_type`, `agent`, `days_in_waiting_list`, `customer_type`, `adr`, `total_of_special_requests`, `has_company`.

`days_in_waiting_list` has near-zero MI but was kept because its ANOVA / Mann–Whitney tests are significant (p = 0.010 / p < 0.001) and it is not redundant with any other feature.

## Validation of the Feature Set (5-fold stratified CV on train, PR-AUC)

| Feature set | n features | Logistic Regression | HistGradientBoosting |
| :--- | ---: | ---: | ---: |
| Raw (A's features) | 25 | 0.6613 ± 0.0055 | 0.7471 ± 0.0041 |
| Raw + selection only | 20 | 0.6601 ± 0.0061 | 0.7460 ± 0.0049 |
| Engineered, no selection | 35 | 0.6860 ± 0.0055 | 0.7464 ± 0.0030 |
| **Engineered + selection (final)** | **30** | **0.6852 ± 0.0058** | **0.7456 ± 0.0045** |

- Engineered features improve the linear model by **+0.024 PR-AUC**.
- For gradient boosting the difference is within one standard deviation: trees already learn these interactions from the raw columns.
- Selection removes 5 columns with no measurable loss.
- These are sanity checks only. The official RQ2 comparison on validation is run by Person C (`FEATURE_SET = "engineered"`).

## PCA Decision

PCA is **not** part of the final pipeline. On the 98 encoded dimensions, 25 components are needed for 90% of variance (37 for 95%), and PC1 + PC2 explain only 25.8% with no visible class separation. Compression is moderate, tree models do not benefit from it, and components cannot be interpreted. It remains an optional step for KNN.

## Notes for Person C

- New skewed numerics (`stay_value`, `adr_per_person`, `total_nights`) are not in `DEFAULT_LOG_COLS`. For linear / KNN models you can try adding them to the log list. Not needed for trees.
- `arrival_season` is a string column, so the existing categorical selectors in `modeling_utils.py` pick it up automatically.
