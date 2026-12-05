# EDA Findings (Person B)

Source: `notebooks/02_eda_features.ipynb`. All numbers are computed on the **train split only** (59,484 rows, cancel rate 27.75%) and come straight from the notebook outputs. Figures are in `figures/`.

## Visualizations

| # | File | What it shows |
| :--- | :--- | :--- |
| 1 | `figures/01_target_leadtime_adr.png` | Target balance; lead time and ADR by outcome |
| 2 | `figures/02_cancel_rate_categorical.png` | Cancel rate by deposit type, market segment, customer type, special requests |
| 3 | `figures/03_month_hotel_leadtime.png` | Cancel rate by month × hotel and by lead-time bucket |
| 4 | `figures/04_correlation_heatmap.png` | Spearman correlation of numeric features and target |
| 5 | `figures/05_cramers_v.png` | Cramér's V between categorical features |
| 6 | `figures/06_engineered_features.png` | Cancel rate by engineered features |
| 7 | `figures/07_mutual_information.png` | Mutual information ranking (feature selection) |
| 8 | `figures/08_pca.png` | PCA explained variance and 2-D projection |
| 9 | `figures/09_feature_set_cv.png` | CV PR-AUC for raw vs engineered feature sets |

## Key Conclusions

1. **Imbalanced target (27.75% canceled).** Always predicting "not canceled" gives 72% accuracy, so PR-AUC, F1 and threshold tuning are the right evaluation tools.
2. **Lead time is the strongest numeric driver.** Median lead time is 78 days (canceled) vs 36 days (kept). Bookings made ≤ 7 days ahead cancel 8.6% of the time; bookings made 181–365 days ahead cancel 40.5%. Spearman with the target: 0.229 (highest numeric).
3. **Sales channel matters most among categories.** Online TA: 35.4% cancel rate; Corporate: 12.2%; Direct: 14.6%. Highest Cramér's V with the target: `agent` 0.274, `market_segment` 0.222, `country` 0.168, `deposit_type` 0.163.
4. **Non-refundable deposits cancel 94.7% of the time** (n = 698). Counter-intuitive; most likely bulk/agency block reservations. Strong but rare signal; worth a sentence in Limitations.
5. **Commitment signals reduce risk.** 0 special requests: 33.6% cancel rate; 4 requests: 9.3%; 5 requests: 4.2%. Repeated guests and company bookings also cancel less.
6. **Customer history is very informative.** Customers whose every previous booking was canceled (`prev_cancel_ratio = 1`, n = 736) cancel again 97.7% of the time.
7. **Seasonality depends on the hotel.** City Hotel 30.3% vs Resort Hotel 23.7%. The Resort Hotel ranges from 13.4% (January) to 33.1% (August); the City Hotel stays between 26% and 34% all year.
8. **The signal is spread across many features.** No numeric feature has |Spearman| > 0.23 with the target, which suggests non-linear models (tree ensembles) will beat linear ones. Person C's baseline results confirm this.

## Statistical Tests (α = 0.05)

| Test | Hypotheses | Result | Decision |
| :--- | :--- | :--- | :--- |
| Chi-square of independence, each categorical feature vs `is_canceled` | H0: independent | p < 0.001 for all 12 tested features | Reject H0 for all |
| One-way ANOVA, `lead_time` across `market_segment` | H0: μ₁ = … = μₖ; H1: at least one mean differs | F = 1039.8, p < 0.001 | Reject H0 |
| Kruskal–Wallis (non-parametric check of the ANOVA) | H0: same distribution in all segments | H = 7376.8, p < 0.001 | Reject H0 |
| ANOVA F-test (`f_classif`) + Mann–Whitney U, each numeric feature vs target | H0: equal means in both classes | Significant for 13 of 15; **not** significant for `arrival_date_day_of_month` (p = 0.16) and `arrival_date_week_number` (p = 0.45) | Both removed in feature selection |

ANOVA is used together with non-parametric tests because `lead_time` and the count features are strongly skewed and group variances differ.

## Answer Toward RQ1

The booking-time factors with the strongest association with cancellation are: **lead time**, **sales channel** (`agent`, `market_segment`), **deposit type**, **customer history** (`prev_cancel_ratio`, `previous_cancellations`), **number of special requests**, and **price / booking value** (`adr`, `stay_value`). Calendar details (day of month, week number) have no measurable effect.

## Answer Toward RQ2 (preliminary, CV on train)

Engineered features improve Logistic Regression PR-AUC from 0.661 to 0.685. Gradient boosting is unchanged (0.747 → 0.746, within one standard deviation). Feature selection removes 5 of 35 columns with no loss. Final answer comes from Person C's validation run with `FEATURE_SET = "engineered"`.

## Points for the Limitations Section

- `Non Refund` deposits behaving like near-certain cancellations suggests that the data mixes group/agency blocks with individual bookings.
- `stay_value` uses ADR as known at booking time; ADR can change after booking in the source system.
- Engineered features use thresholds chosen from domain sense (e.g. last minute = ≤ 7 days), not tuned.
