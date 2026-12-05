# Report Sections: Exploratory Data Analysis and Feature Engineering (Person B)

> Ready to paste into the final report (Part 1, after "Data Preprocessing").
> Source of every number: `notebooks/02_eda_features.ipynb` (train split only, 59,484 rows) and `data/processed/data_summary.json`.
> Figure numbers refer to files in `figures/`.

---

## 4. Exploratory Data Analysis

All exploratory analysis, statistical tests and feature-selection scores were computed on the **training split only**. Validation and test data were not inspected, so no information from them influenced feature decisions.

### 4.1 Summary statistics

The training split contains 59,484 bookings described by 25 features (15 numeric, 10 categorical) and has no missing values after Person A's cleaning. The target is moderately imbalanced: 27.75% of bookings are canceled.

Many count features are dominated by zeros and are strongly right-skewed: `babies` is zero in 98.9% of rows, and `days_in_waiting_list`, `previous_cancellations` and `previous_bookings_not_canceled` are almost always zero. `lead_time` ranges from 0 to 737 days (median 48), and `adr` ranges from 0 to 510 EUR (median 99). Because of this skew, Spearman correlation and non-parametric tests are used alongside their parametric versions.

### 4.2 Feature distributions (Figures 1–3)

- **Target.** 42,979 kept vs 16,505 canceled bookings in train. A model that always predicts "not canceled" would already reach 72% accuracy, which is why the project uses PR-AUC, ROC-AUC and F1 rather than accuracy.
- **Lead time.** Canceled bookings are made much earlier: median 78 days vs 36 days for kept bookings. The cancel rate rises from 8.6% for bookings made within 7 days to 40.5% for bookings made 181–365 days ahead.
- **Price.** Canceled bookings are slightly more expensive (median ADR 110 vs 95 EUR).
- **Seasonality.** The City Hotel cancels more overall (30.3% vs 23.7%). The Resort Hotel is strongly seasonal, from 13.4% in January to 33.1% in August, while the City Hotel stays between 26% and 34% all year.

### 4.3 Cancellation drivers (Figure 2)

| Factor | Lowest cancel rate | Highest cancel rate |
| :--- | :--- | :--- |
| Market segment | Corporate 12.2% | Online TA 35.4% |
| Customer type | Group 8.0% | Transient 30.1% |
| Deposit type | No Deposit 27.0% | Non Refund 94.7% (n = 698) |
| Special requests | 5 requests: 4.2% | 0 requests: 33.6% |

The non-refundable result is counter-intuitive: guests who cannot get their money back cancel almost always. The most likely explanation is that these rows are agency or group block reservations rather than individual guests. It is a strong but rare signal (1.2% of bookings).

### 4.4 Correlation analysis (Figures 4–5)

No numeric feature is strongly correlated with the target; the strongest Spearman correlations are `lead_time` (0.229), `adr` (0.143) and `total_of_special_requests` (−0.129). The predictive signal is therefore spread across many features and their interactions, which suggests that tree-based ensembles will outperform linear models.

Redundant pairs found:
- `arrival_date_week_number` and the month number: Spearman 0.995 (almost the same variable).
- `market_segment` and `distribution_channel`: Cramér's V 0.65 (both describe how the booking was sold).

Among categorical features, the strongest association with cancellation (Cramér's V) is `agent` (0.274), followed by `market_segment` (0.222), `country` (0.168) and `deposit_type` (0.163).

### 4.5 Statistical tests (α = 0.05)

**Chi-square test of independence.** For each of 12 categorical and binary features vs `is_canceled`, H0 (independence) is rejected with p < 0.001.

**One-way ANOVA: lead time across market segments.**
- H0: mean lead time is the same in all market segments (μ₁ = μ₂ = … = μₖ).
- H1: at least one segment has a different mean lead time.
- Result: F = 1039.8, p < 0.001 → H0 rejected. Because lead time is skewed and group variances differ, the result was confirmed with the Kruskal–Wallis test (H = 7376.8, p < 0.001). Groups and travel agents book months ahead (median lead time 107 days for Groups, 81 for Offline TA/TO, 55 for Online TA), while Corporate and Aviation customers book within a week (median 5 and 3 days). Lead time and sales channel are therefore intertwined. Note that Offline TA/TO has long lead times but a low cancel rate (14.8%), so lead time alone does not explain cancellations and the model needs both features.

**ANOVA F-test for each numeric feature vs the target** (two groups: canceled vs kept), checked with Mann–Whitney U. Differences are significant for 13 of 15 numeric features. `arrival_date_day_of_month` (p = 0.16) and `arrival_date_week_number` (p = 0.45) show no relation to cancellation.

### 4.6 Key conclusions from EDA

1. The target is moderately imbalanced (27.75%), so threshold-independent metrics and threshold tuning are needed.
2. Lead time is the strongest single driver: early bookings cancel far more often than last-minute ones.
3. The sales channel matters most among categories: online travel agents cancel almost three times as often as corporate clients.
4. Commitment signals (special requests, repeated guest, company booking) reduce cancellation risk.
5. Past behaviour predicts future behaviour: customers who canceled all previous bookings cancel again 97.7% of the time.
6. Calendar details (day of month, week number) carry no signal.

**Answer to RQ1.** The booking-time factors most strongly associated with cancellation are lead time, sales channel (agent and market segment), deposit type, customer cancellation history, number of special requests, and price/booking value.

---

## 5. Feature Engineering

### 5.1 New features

Ten features were created in `src/features.py`. All are computed from the booking row itself, so they cannot leak information between splits.

| Feature | Definition | Evidence (train) |
| :--- | :--- | :--- |
| `total_nights` | weekend + week nights | MI 0.0106 |
| `total_guests` | adults + children + babies | MI 0.0058 |
| `has_kids` | children or babies present | 34.3% vs 27.0% cancel rate |
| `adr_per_person` | ADR / total guests | MI 0.0327 |
| `stay_value` | ADR × total nights (estimated booking value) | **MI 0.0432, highest of all features** |
| `weekend_share` | weekend nights / total nights | MI 0.0030 |
| `prev_cancel_ratio` | previous cancellations / all previous bookings | ratio = 1 → 97.7% cancel rate |
| `has_special_request` | at least one special request | 22.0% vs 33.6% |
| `is_last_minute` | lead time ≤ 7 days | 8.6% vs 32.9% |
| `arrival_season` | month mapped to season | MI 0.0027 |

### 5.2 Feature selection

Features were ranked by **mutual information** with the target (captures non-linear relations; Figure 7) and checked for **redundancy** (Spearman, Cramér's V). A feature was removed only if it was weak *and* its information was already covered by a kept feature.

| Removed feature | Reason |
| :--- | :--- |
| `arrival_date_week_number` | Duplicates month (Spearman 0.995); no relation to target (p = 0.45) |
| `arrival_date_day_of_month` | No relation to target (p = 0.16, MI 0.0016) |
| `distribution_channel` | Redundant with `market_segment` (Cramér's V 0.65) |
| `babies` | 98.9% zeros; kept inside `total_guests` and `has_kids` |
| `stays_in_weekend_nights` | Fully covered by `total_nights` and `weekend_share` |

The final feature set has **30 features**: 25 original + 10 engineered − 5 removed.

### 5.3 PCA

PCA was applied to the scaled, one-hot encoded matrix (98 dimensions). 25 components are needed to keep 90% of the variance (37 for 95%), and the first two components explain only 25.8% with no visible separation between classes (Figure 8). Because the compression is moderate, tree models do not benefit from it, and components cannot be interpreted, PCA was **not** included in the final pipeline.

### 5.4 Effect of the feature work (5-fold stratified CV on train, PR-AUC)

| Feature set | Features | Logistic Regression | Gradient Boosting |
| :--- | ---: | ---: | ---: |
| Original | 25 | 0.661 | 0.747 |
| Original + selection | 20 | 0.660 | 0.746 |
| Engineered, no selection | 35 | 0.686 | 0.746 |
| **Engineered + selection (final)** | **30** | **0.685** | **0.746** |

Engineered features improve the linear model by about 0.024 PR-AUC. Gradient boosting does not change (differences are within one standard deviation, about 0.004), because trees already learn these interactions from the raw columns. Feature selection removes five columns with no loss. **Preliminary answer to RQ2:** domain features help simple models and make the final feature set smaller and easier to interpret, but they do not raise the performance ceiling of the best ensemble model. The final RQ2 answer is given by the modeling section on the validation set.

---

## Limitations related to EDA and features

- Non-refundable deposits behaving like near-certain cancellations suggest the data mixes agency/group block reservations with individual bookings.
- `stay_value` and `adr_per_person` use ADR as recorded in the dataset; prices may change after booking.
- Thresholds in engineered flags (e.g. last minute = 7 days) were chosen from domain sense, not tuned.
- `total_of_special_requests` is assumed to be known at booking time; some requests may be added later (see PROJECT_CONTRACT).
