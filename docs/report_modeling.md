# Report Sections: Modeling and Evaluation (Person C)

> Ready to paste into the final report, after Person B's "Feature Engineering" (section 5).
> Sources of every number:
> - `notebooks/03_modeling.ipynb`: Run 1, raw features
> - `notebooks/03_modeling_engineered.ipynb`: Run 2, engineered features
> - `notebooks/04_final_evaluation.ipynb`: selection, test, RQ2, RQ3
> - result files under `results/`
>
> Figure paths refer to `results/figures/`.

---

## 6. Modeling

### 6.1 Setup and leakage control

The task is binary classification of `is_canceled`. Models were trained on the training split (59,484 bookings) and compared on the validation split (12,747). The test split (12,747) was used **once**, for the final model only.

Every model is an sklearn `Pipeline`: *feature step → preprocessing → classifier*. Encoders, scalers and Person B's feature transformer are therefore fit inside the training data (and inside each cross-validation fold), and no information leaks from validation or test. Preprocessing depends on the model family:

| Family | Models | Preprocessing |
| :--- | :--- | :--- |
| Linear / distance | Logistic regression, KNN | one-hot encoding; `log1p` on skewed numeric columns (`lead_time`, `stays_in_week_nights`; with engineered features also `total_nights`, `stay_value`, `adr_per_person`); standard scaling |
| Tree-based | Decision tree, Random forest, Hist. gradient boosting | ordinal encoding of categories, no scaling |

All metrics come from one shared function (`src/evaluate.py`). **PR-AUC (average precision) is the main metric.**
- The target is imbalanced: 27.75% of bookings are canceled. A model that always predicts "not canceled" reaches 72% accuracy but is useless.
- PR-AUC measures how well a model ranks cancellations above kept bookings. A random model scores the base rate (0.2775).
- ROC-AUC, F1, precision and recall are reported alongside it.

Every experiment was run twice with an identical budget and seed: **Run 1** on Person A's 25 raw features and **Run 2** on Person B's 30 engineered features.

### 6.2 Baseline models (default settings, Run 1)

| Model | Train PR-AUC | Val PR-AUC | Gap | Val ROC-AUC | Val F1 @0.5 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Dummy (always majority) | 0.2775 | 0.2775 | 0.000 | 0.500 | 0.000 |
| Logistic regression | 0.6630 | 0.6695 | −0.006 | 0.841 | 0.577 |
| KNN (k = 15) | 0.7277* | 0.6453 | 0.082 | 0.824 | 0.585 |
| Decision tree (unrestricted) | 0.9999 | 0.4534 | **0.547** | 0.713 | 0.584 |
| Random forest (200 trees) | 1.0000 | 0.7457 | **0.254** | 0.879 | 0.663 |
| Hist. gradient boosting | 0.7811 | **0.7530** | 0.028 | 0.884 | 0.654 |

\*KNN train scores use a 10,000-row sample for speed.

- Every model beats the dummy floor.
- The tree ensembles clearly beat the linear and distance-based models, which agrees with Person B's finding that the signal is spread across many features and their interactions.
- The unrestricted decision tree is the clearest case of **overfitting**: it memorizes the training data (train PR-AUC 0.9999) and generalizes poorly (0.4534). Random forest also memorizes the training data but still generalizes well.

### 6.3 Class imbalance

Three strategies were compared on logistic regression, random forest and boosting:
- **No handling.**
- **`class_weight="balanced"`:** errors on cancellations cost more.
- **Random undersampling** of the majority class in train only, to 16,505 vs 16,505.

Each model was also evaluated at the **F1-optimal threshold** chosen on validation. SMOTE was not used, because interpolating between neighbours makes little sense for categorical features such as `market_segment`.

| Boosting (Run 1) | Val PR-AUC | Threshold | F1 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| No handling | **0.7530** | 0.50 | 0.654 | 0.716 | 0.602 |
| No handling + tuned threshold | 0.7530 | 0.34 | **0.691** | 0.630 | 0.765 |
| Class weight | 0.7510 | 0.50 | 0.683 | 0.580 | 0.829 |
| Class weight + tuned threshold | 0.7510 | 0.57 | 0.690 | 0.630 | 0.761 |
| Undersampling | 0.7462 | 0.50 | 0.678 | 0.574 | 0.827 |
| Undersampling + tuned threshold | 0.7462 | 0.58 | 0.689 | 0.636 | 0.751 |

- Class weights and undersampling **do not improve ranking quality**: PR-AUC is highest without them. They mainly shift the effective decision threshold.
- After threshold tuning, all three strategies reach the same F1 (≈ 0.69 for both tree ensembles, ≈ 0.64 for logistic regression).
- The same pattern holds in Run 2.

**Decision:** train on the original data and handle the imbalance by choosing the decision threshold on validation.

### 6.4 Hyperparameter tuning

Each classifier was tuned with `RandomizedSearchCV` on the training set only:
- `StratifiedKFold` (shuffled, seed 42);
- scored by PR-AUC;
- the best setting refit on the full training set.

| Model | Trials × folds | Searched | Best setting (Run 1, raw) |
| :--- | :--- | :--- | :--- |
| Hist. gradient boosting | 25 × 5 | learning rate, iterations, leaf nodes, min samples per leaf, L2 | lr = 0.068, 351 iterations, 76 leaves, min leaf 23, L2 = 2.34 |
| Random forest | 15 × 5 | trees, max depth, min samples per leaf, max features | 250 trees, depth 18, min leaf 1, 30% of features |
| Decision tree | 30 × 5 | max depth, min samples per leaf, criterion, max features | depth 12, min leaf 50, gini |
| Logistic regression | 15 × 5 | regularization C | C = 21.4 |
| KNN | 8 × 3 | k, weighting | k = 56, uniform |

KNN used fewer folds and no fold-train scores because prediction is slow on 60,000 rows.

| Model (Run 1, raw) | Default val PR-AUC | Tuned CV PR-AUC | Tuned val PR-AUC | Gap default → tuned |
| :--- | ---: | ---: | ---: | :--- |
| Logistic regression | 0.6695 | 0.6618 | 0.6714 | −0.006 → −0.008 |
| KNN | 0.6453 | 0.6635 | 0.6756 | 0.082 → 0.017 |
| Decision tree | 0.4534 | 0.6949 | 0.7052 | **0.547 → 0.025** |
| Random forest | 0.7457 | 0.7541 | 0.7578 | 0.254 → 0.186 |
| **Hist. gradient boosting** | 0.7530 | 0.7573 | **0.7646** | 0.028 → 0.088 |

- **Tuning fixes the decision tree's overfitting.** Limiting depth and leaf size raises validation PR-AUC from 0.453 to 0.705.
- **Random forest still overfits partly** (gap 0.186).
- **Boosting chose a larger model** with a bigger gap (0.088), but its validation score still improved.
- **CV and validation scores agree** within 0.013 for every model, so the CV estimates are reliable.

Figures:
- `fig_train_vs_val_pr_auc_raw.png`: train vs validation PR-AUC, default and tuned;
- `fig_pr_curves_raw.png`, `fig_roc_curves_raw.png`: validation curves of the tuned models.

---

## 7. Evaluation

### 7.1 Model selection

The selection rule was written down **before** Run 2 and applied mechanically to all 10 candidates (5 models × 2 feature sets).

1. **Safety:** |CV − validation PR-AUC| < 0.02. All 10 passed; the largest difference was 0.012.
2. **Rank** by validation PR-AUC.
3. **Statistical check** with a paired bootstrap: 1,000 resamples of the validation set, every candidate scored on the same resample. The leader beats a competitor only if the 95% interval of the difference excludes 0 **and** the difference is ≥ 0.005.
4. **Ties:** prefer raw features, then faster training, then the smaller train/validation gap.

| Candidate | Val PR-AUC (95% CI) | Leader minus candidate (95% CI) | Result |
| :--- | :--- | :--- | :--- |
| **Gradient boosting, raw** | **0.7646** (0.751–0.778) | — | leader |
| Gradient boosting, engineered | 0.7605 | 0.0041 (0.0000–0.0084) | tie (< 0.005) |
| Random forest, raw | 0.7578 | 0.0068 (0.0018–0.0119) | leader better |
| Random forest, engineered | 0.7505 | 0.0141 (0.0079–0.0200) | leader better |
| Decision tree (both) | 0.705 | ≈ 0.059 | leader better |
| Logistic regression, engineered | 0.6876 | 0.0770 | leader better |
| KNN (both), logistic regression raw | 0.669–0.676 | 0.089–0.096 | leader better |

**Selected model: hist. gradient boosting on the raw features.** It is tied only with its own engineered version, and the tie-break prefers the simpler raw pipeline. All 10 candidates are listed in `results/model_comparison.csv`.

### 7.2 Effect of feature engineering (RQ2)

The same paired bootstrap compares each model on engineered vs raw features (Figure `fig_rq2_engineered_minus_raw.png`, file `results/rq2_feature_set_comparison.csv`).

| Model | Raw | Engineered | Difference (95% CI) | Verdict |
| :--- | ---: | ---: | :--- | :--- |
| Logistic regression | 0.6714 | 0.6876 | **+0.0163** (+0.0097, +0.0231) | engineered better |
| KNN | 0.6756 | 0.6688 | −0.0068 (−0.0138, +0.0001) | no clear difference |
| Decision tree | 0.7052 | 0.7053 | +0.0001 (−0.0068, +0.0073) | no clear difference |
| Random forest | 0.7578 | 0.7505 | −0.0072 (−0.0115, −0.0027) | raw better |
| Gradient boosting | 0.7646 | 0.7605 | −0.0041 (−0.0084, −0.0000) | raw better, below 0.005 |

**Answer to RQ2.**
- **Linear model:** the engineered domain features and feature selection improve logistic regression by about **0.016 PR-AUC (+2.4%)**. This confirms Person B's cross-validation result.
- **Tree models:** they do not improve. The decision tree and KNN are unchanged. Random forest gets slightly worse and overfits more (gap 0.186 → 0.211). Gradient boosting is marginally worse, by less than the selection threshold.

Tree ensembles already learn interactions such as price × nights from the raw columns, so pre-computing them adds no information. Removing `arrival_date_week_number`, which the raw boosting model still uses a little (section 7.6), is one possible reason for the small loss. Feature engineering therefore helps simple, interpretable models but does **not raise the performance ceiling**. No model moved by more than 0.05, so there is no sign of leakage from the feature step.

### 7.3 Decision threshold and business trade-off

The model outputs a cancellation probability, and the hotel needs a yes/no flag. The threshold was chosen on **validation only**. The default is the **F1-optimal threshold, 0.375**. Other operating points on validation, per 1,000 bookings (`results/final_operating_points.csv`):

| Operating point | Threshold | Recall | Precision | Caught | Missed | False alarms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default 0.5 | 0.500 | 0.632 | 0.717 | 175 | 102 | 69 |
| **F1-optimal** | **0.375** | **0.748** | **0.653** | **207** | **70** | **110** |
| Recall ≥ 80% | 0.310 | 0.800 | 0.613 | 222 | 55 | 140 |
| Recall ≥ 85% | 0.254 | 0.850 | 0.575 | 236 | 42 | 174 |

If a missed cancellation costs *k* times as much as a false alarm (`results/final_cost_thresholds.csv`), the cost-minimizing threshold is:

| *k* | Threshold | Recall | Precision |
| ---: | ---: | ---: | ---: |
| 1 | 0.50 | 0.63 | 0.72 |
| 2 | 0.34 | 0.78 | 0.63 |
| 3 | 0.24 | 0.87 | 0.57 |
| 5 | 0.15 | 0.93 | 0.49 |

**The two error types:**
- A **missed cancellation** is a room released late that may stay empty (lost revenue).
- A **false alarm** can lead to overbooking and relocating a guest, or to an unnecessary confirmation call.

Which costs more depends on the hotel. The F1-optimal threshold is a neutral default, and the tables let a hotel choose its own trade-off (Figure `fig_threshold_tradeoff_raw.png`).

### 7.4 Final test results

The selected model, its parameters and its threshold were frozen. Then the model was evaluated **once** on the test set (`results/final_metrics.json`, Figure `fig_final_test_evaluation.png`).

| | PR-AUC | ROC-AUC | F1 | Precision | Recall | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation @ 0.375 | 0.7646 | 0.8887 | 0.6972 | 0.6529 | 0.7478 | 0.8197 |
| **Test @ 0.375** | **0.7651** | **0.8917** | **0.6947** | **0.6495** | **0.7467** | **0.8179** |
| Test @ 0.5 | 0.7651 | 0.8917 | 0.6704 | 0.7106 | 0.6344 | 0.8269 |

- **Test PR-AUC is 0.765 (95% bootstrap CI 0.753–0.778)**, 2.8 times the base rate. ROC-AUC is 0.892.
- **Test matches validation almost exactly**, so model selection and threshold tuning did not overfit the validation set.
- **Confusion matrix at 0.375** (12,747 test bookings):
  - 2,641 of 3,537 cancellations caught (74.7%) and 896 missed;
  - 1,425 false alarms among 9,210 kept bookings;
  - 65% of flagged bookings really cancel.

### 7.5 Temporal generalization (RQ3, secondary)

The protocol follows `PROJECT_CONTRACT.md`. After the test evaluation, all splits were pooled. The selected architecture with its fixed parameters was refit on **2015–2016 arrivals** (53,873 bookings) and evaluated on **2017 arrivals** (31,105 bookings), at the same threshold. `arrival_date_year` was never a feature. Results are in `results/temporal_check.json`.

| | Cancel rate | PR-AUC | PR-AUC / base rate | ROC-AUC | F1 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stratified test | 27.8% | 0.765 | 2.76 | 0.892 | 0.695 | 0.650 | 0.747 |
| 2017 (trained on 2015–2016) | 32.1% | 0.652 | 2.03 | 0.803 | 0.578 | 0.661 | 0.513 |

- **Performance degrades on a later year.** ROC-AUC drops by 0.09, so the ranking itself gets worse, not only the base rate.
- **The cancellation rate shifted** from 25.3% to 32.1%. At the fixed threshold the model flags only 24.9% of 2017 bookings, so recall falls to 51% while precision holds (0.66).
- **The random split overestimates real-world performance.** In deployment the model should be retrained regularly and its threshold recalibrated on recent bookings.
- Caveats: the dataset ends in August 2017, so the evaluation year covers January–August only. The training period also has fewer rows than the stratified train split. The hyperparameters and threshold were chosen on random splits that include 2017 bookings, so the check is not fully out-of-time and may be slightly optimistic.

### 7.6 Feature importance

Permutation importance of the final pipeline on validation: each column was shuffled 10 times and the drop in PR-AUC recorded (`results/feature_importance.csv`, Figure `fig_feature_importance.png`).

| Rank | Feature | PR-AUC drop | Rank | Feature | PR-AUC drop |
| ---: | :--- | ---: | ---: | :--- | ---: |
| 1 | `country` | 0.158 | 6 | `previous_cancellations` | 0.063 |
| 2 | `lead_time` | 0.141 | 7 | `deposit_type` | 0.046 |
| 3 | `agent` | 0.126 | 8 | `customer_type` | 0.045 |
| 4 | `total_of_special_requests` | 0.122 | 9 | `adr` | 0.034 |
| 5 | `market_segment` | 0.107 | 10 | `previous_bookings_not_canceled` | 0.025 |

- The model relies on the drivers identified in Person B's EDA (RQ1): lead time, sales channel (`agent`, `market_segment`), special requests, customer history, deposit type and price.
- `country` ranks first, higher than its Cramér's V (0.168) suggests. It most likely contributes through interactions with channel and lead time.
- `babies`, `has_company`, `is_repeated_guest`, `days_in_waiting_list`, `distribution_channel` and `stays_in_weekend_nights` contribute almost nothing. This agrees with Person B's feature selection.

**Interpretation of the most important features.** The cancel rates below are on the training split, from Person B's EDA unless marked otherwise.

| Feature | What the data shows | Why it plausibly matters |
| :--- | :--- | :--- |
| `country` | Portuguese guests (31% of bookings) cancel **35.9%** of the time, against 19.2% (UK), 19.4% (France) and 19.8% (Germany).* Guests from China (49.7%), Brazil (36.8%) and Italy (36.2%) cancel even more often, but are far fewer.* Portuguese guests also book much later (median lead time 24 vs 58 days for other countries).* | Cancellation rates differ widely between countries, and not simply between domestic and foreign guests. Domestic guests may find it easier to cancel because they have no flights booked, but this does not explain the high rates for China, Brazil and Italy. Portuguese guests cancel often *despite* short lead times, so `country` carries information that lead time alone does not. This may be part of why it ranks first. The data do not show the reasons behind the differences. |
| `lead_time` | 8.6% cancel rate for bookings made ≤ 7 days ahead, 40.5% for 181–365 days | The longer the time until arrival, the more time plans have to change. Early bookers also often reserve as a back-up and cancel once they decide. |
| `agent` | Strongest categorical association with the target (Cramér's V 0.274) | Individual travel agents have their own booking and cancellation practices, e.g. reserving room blocks for clients and releasing the unsold rooms. |
| `total_of_special_requests` | 33.6% cancel rate with 0 requests, 9.3% with 4, 4.2% with 5 | A guest who asks for a cot, a quiet room or a late check-in is planning a real stay. Requests signal commitment. |
| `market_segment` | Online TA 35.4% vs Corporate 12.2% and Direct 14.6% | Online agencies make it easy to book several options and cancel for free. Corporate and direct guests have a concrete reason to travel. |
| `previous_cancellations` | Guests who canceled all previous bookings cancel again 97.7% of the time | Past behaviour repeats: habitual cancellers stay habitual cancellers. |
| `deposit_type` | Non Refund 94.7% canceled (n = 698) | Counter-intuitive. These rows most likely mark agency or group block reservations (see Limitations), not individual guests losing money. |
| `customer_type` | Transient 30.1% vs Group 8.0% | Individual trips are easier to cancel than organized group or contract stays. |
| `adr` | Canceled bookings are slightly more expensive (median 110 vs 95 EUR) | Expensive bookings give a stronger incentive to keep looking for a better offer and cancel. |

\*Computed for this report on the training split (`country` is grouped by Person A into the 15 most frequent countries plus "Other").

Together, the top features describe two profiles:
- **Low commitment, high risk:** booked early through an online or travel agent, no special requests, a history of cancellations, a guest from a country with a high cancel rate (e.g. Portugal, Italy, Brazil or China).
- **High commitment, low risk:** booked shortly before arrival, direct or corporate, with special requests.

Most of the model's errors (section 7.7) are bookings that fit one profile but behave like the other.

### 7.7 Error analysis

Full analysis: `docs/error_analysis.md`.
- **Missed cancellations look like kept bookings.** They have short-to-medium lead times (65 days on average, like kept bookings, vs 120 for caught cancellations) and many special requests.
  - **By rate**, the model is weakest on last-minute bookings (**81% of cancellations missed** for lead time ≤ 7 days) and low-risk channels (Direct 72% and Corporate 60% missed).
  - **By count**, most of the 896 misses are Online TA bookings (574, 64%), because that segment is by far the largest. Direct accounts for 21% of misses, lead time ≤ 7 days for 19% and Corporate for 6% (channel and lead-time groups overlap).
- **False alarms look like cancellations.** They are Online TA bookings made months ahead with few special requests. Online TA accounts for 81% of false alarms.
- **The model is strongest** on non-refundable deposits (recall 0.99, precision 0.98), groups and very early bookings.
- Most errors are bookings whose booking-time profile matches the opposite class. They cannot be resolved without information that arrives after booking (removed as leakage).

---

## 8. Conclusions from Modeling

**Answer to RQ3.**
- **Model ranking:** tree ensembles clearly beat linear and distance-based models. Hist. gradient boosting is best, ahead of random forest by a small but statistically reliable margin (+0.007 PR-AUC). It also overfits much less than random forest (train/validation gap 0.088 vs 0.186) and trains faster.
- **Final metrics:** with a validation-chosen threshold it reaches **test PR-AUC 0.765, ROC-AUC 0.892 and F1 0.695**, catching three out of four cancellations, with nearly identical validation and test scores.
- **Over time:** generalization across arrival years is weaker (2017 PR-AUC 0.652, ROC-AUC 0.803), because the cancellation rate and booking patterns shift.

**Practical recommendations**
1. Use the model to **rank bookings by cancellation risk**, for targeted confirmation messages, deposit policies or overbooking buffers.
2. Start from the F1-optimal threshold (0.375) and adjust it with the operating-point and cost tables to the hotel's own cost of a missed cancellation vs a false alarm.
3. **Retrain regularly and recalibrate the threshold** on recent bookings, because performance drops when the cancellation rate shifts.
4. Treat low scores for last-minute, direct or corporate bookings as "rarely cancels", not "never cancels".

## 9. Answers to the Research Questions

**RQ1: Which booking-time factors show the strongest statistical association with cancellation risk?**

Two independent kinds of evidence agree. Person B's statistical analysis on the training split (chi-square, ANOVA, Kruskal–Wallis, Mann–Whitney, Cramér's V, mutual information) identifies the drivers. The final model's permutation importance on validation shows the same factors are the ones it relies on most:

| Factor | Statistical evidence (Person B) | Model importance rank |
| :--- | :--- | ---: |
| Lead time | Strongest numeric correlation (Spearman 0.229); cancel rate 8.6% (≤ 7 days) vs 40.5% (181–365 days) | 2 |
| Sales channel (`agent`, `market_segment`) | Strongest categorical associations (Cramér's V 0.274 and 0.222); Online TA 35.4% vs Corporate 12.2% | 3, 5 |
| Country | Cramér's V 0.168; cancel rates range from 19–20% (UK, France, Germany) to 35.9% (Portugal) and 49.7% (China) (computed in section 7.6) | 1 |
| Special requests | 33.6% (0 requests) down to 4.2% (5 requests) | 4 |
| Customer history (`previous_cancellations`) | 97.7% cancel rate when every previous booking was canceled | 6 |
| Deposit type | Non Refund 94.7% canceled (rare, n = 698) | 7 |
| Price (`adr`) | Canceled bookings slightly more expensive (median 110 vs 95 EUR) | 9 |

Calendar details (day of month, week number), babies and waiting-list days show little or no association and contribute little to the model.

**RQ2: How much do engineered features and feature selection improve performance compared to raw features?**

- **Linear model:** logistic regression improves by **+0.016 PR-AUC (+2.4%)**, a statistically clear gain (95% CI +0.010 to +0.023).
- **Tree models:** no gain. The decision tree and KNN are unchanged, random forest is slightly worse (−0.007), and gradient boosting is marginally worse (−0.004, below the threshold that counts as a real difference).

The engineered features help simple models but do not raise the performance ceiling, because tree ensembles learn the same interactions from the raw columns. Feature selection trims the engineered set from 35 to 30 columns with almost no change in Person B's cross-validation check (about 0.001 PR-AUC), but the result is still larger than the raw set (25). The final model uses the 25 raw features.

**RQ3: Which classifier achieves the best balance of ROC-AUC, PR-AUC and F1 without overfitting, and how well does it generalize across arrival years?**

- **Best model:** hist. gradient boosting. It has the best validation PR-AUC (0.765), ROC-AUC (0.889) and F1 (0.697), and it beats random forest by a small but statistically reliable margin (+0.007).
- **Overfitting:** its train/validation gap (0.088) is moderate and far below random forest's (0.186). Its test scores (PR-AUC 0.765, ROC-AUC 0.892, F1 0.695) match validation almost exactly.
- **Model families:** tree ensembles clearly beat the linear (logistic regression, 0.671) and distance-based (KNN, 0.676) models.
- **Across years:** trained on 2015–2016 and evaluated on 2017, the model degrades (PR-AUC 0.652, ROC-AUC 0.803, recall 0.51 at the fixed threshold). The cancellation rate rose from 25% to 32%. The model generalizes across years only partially and needs regular retraining.

## Limitations related to modeling

- **Temporal drift:** the model is evaluated on a random split. The 2017 check shows real-world performance would be lower without regular retraining.
- **Non Refund deposits** (97% canceled) probably reflect agency or group blocks. The model's near-perfect performance on them is a property of the data, not of guest behaviour.
- **Booking-time assumptions:** `adr` and `total_of_special_requests` are assumed to be known at booking. If they are updated later, the results are slightly optimistic.
- **Tuning budget:** randomized search with 8–30 trials per model may not find the global optimum. For the final model the top five boosting trials lie within 0.0006 CV PR-AUC of each other (fold standard deviation 0.0036), so the remaining gain is likely small.
- **Single validation split for selection:** the threshold and model choice use one validation set. The bootstrap intervals quantify, but do not remove, this uncertainty.

## 10. Future Improvements

1. **Time-aware training and validation.** The 2017 check shows the largest weakness: performance drops as booking behaviour drifts. Future work should:
   - validate with rolling time windows (train on past months, test on the next months) instead of a random split;
   - retrain the model on a schedule, e.g. monthly;
   - monitor the cancellation rate and the model's score distribution, so retraining is triggered when drift appears.
2. **Probability calibration and hotel-specific thresholds.** In the temporal check, the fixed threshold (0.375, tuned on the random validation split) flagged too few 2017 bookings. Two fixes:
   - calibrate the predicted probabilities (Platt scaling or isotonic regression) so that "40% risk" really means 40%;
   - choose the threshold per hotel from its real costs of an empty room vs a relocated guest, using the cost framework in section 7.3.
3. **Richer data.** Most errors are bookings that look like the opposite class at booking time, so more information is needed, not a better algorithm. Useful additions:
   - customer-level history across all of a guest's bookings;
   - booking-channel and agent metadata (e.g. agency type, block reservation flags), which would also explain the Non Refund anomaly;
   - booking-date features (arrival date minus lead time: the weekday and season when the booking was made), which the dataset allows but this project did not use;
   - external signals such as local events, holidays and competitor prices.

   Separating group/agency blocks from individual bookings would make the model easier to interpret.
4. **Models designed for categorical data.** CatBoost or LightGBM with native categorical handling could use `country` and `agent` without the top-15 grouping and the ordinal encoding. With a larger tuning budget (e.g. Bayesian optimization) they may improve on the current gradient boosting model.
5. **Explaining individual predictions.** SHAP values would show why a specific booking was flagged, e.g. "long lead time + online agent + no special requests". That helps front-desk staff decide how to act on a flag and builds trust in the model.
6. **Predicting when, not only whether.** A follow-up model could predict how close to arrival a cancellation will happen, because a late cancellation is much more costly than an early one. Survival analysis, or a model of days-before-arrival, fits this question.
