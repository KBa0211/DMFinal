# Hotel Booking Cancellation Prediction

**Team:** Көшербай Батырхан Мұхтарұлы (data foundation, preprocessing), Нурмагамбетова Мадина Ануаровна (exploratory analysis, feature engineering), Абдуллахан Ардак Мырзаханович (modeling, evaluation)

## Summary

We predict whether a hotel booking will be canceled, using only information available at booking time. After cleaning, the data contain 84,978 bookings from two Portuguese hotels, of which 27.75% were canceled. We compared five classifiers on two feature sets. The best was histogram-based gradient boosting on the 25 original features, with a **test PR-AUC of 0.765, ROC-AUC of 0.892 and F1 of 0.695**. It catches about three out of four cancellations, and 65% of the bookings it flags are really canceled. Performance is clearly lower when the model is trained on 2015–2016 and applied to 2017 (PR-AUC 0.652), so a deployed model would need regular retraining.

## 1. Problem and Research Questions

Cancellations affect hotel revenue, room planning and staffing. A late cancellation can leave a room empty, while overbooking without a reliable forecast can force the hotel to relocate guests. A cancellation probability for each booking helps a hotel set overbooking buffers, choose deposit policies and decide which guests to contact for confirmation.

The task is binary classification of `is_canceled` (1 = canceled, 0 = not canceled). We ask three questions:

- **RQ1.** Which booking-time factors are most strongly associated with cancellation?
- **RQ2.** How much do engineered features and feature selection improve performance compared with the original cleaned features?
- **RQ3.** Which type of classifier gives the best balance of ROC-AUC, PR-AUC and F1 without overfitting, and how well does it generalize across arrival years?

## 2. Dataset and Preprocessing

We use the Hotel Booking Demand dataset [1], which covers arrivals at a City Hotel and a Resort Hotel from July 2015 to August 2017. The raw file has 119,390 rows and 32 columns, with a cancellation rate of 37.04%. The target also counts 1,207 no-shows as cancellations. Values are missing in `company` (94.31%), `agent` (13.69%), `country` (0.41%) and `children` (4 rows).

| Step | Action | Result |
| :--- | :--- | :--- |
| Leakage | Dropped `reservation_status`, `reservation_status_date`, `assigned_room_type`, `required_car_parking_spaces`, `booking_changes` | 5 columns removed |
| `company` | Replaced by the binary flag `has_company` | 1 column replaced |
| Duplicates | Removed rows identical in all remaining columns | 34,247 rows removed |
| Invalid rows | Removed bookings with no guests (163), a negative daily rate (1) or a rate above 1,000 EUR (1) | 84,978 rows left |
| Missing values | `children` = 0, `country` = "Unknown", `agent` = "NoAgent" | No missing values |
| Rare categories | Kept the 15 most frequent values of `agent` and `country` in train, grouped the rest as "Other" | 16 levels each |

The five leakage columns are known or updated only after booking. For example, none of the 7,416 raw bookings with a parking space was canceled. We kept statistical outliers such as lead times of up to 737 days, because they are plausible bookings.

**Deduplication has a large effect.** The removed rows had a cancellation rate of 60%, which explains almost all of the drop from 37.04% to 27.75%. They include 13,595 of the 14,587 non-refundable bookings. The dataset has no booking ID, so we cannot tell repeated records from genuine block reservations with identical details. We removed them so that copies of one booking would not appear in both train and test.

The cleaned data have 25 model features (15 numeric, 10 categorical). We split them 70/15/15, stratified by the target, into train (59,484), validation (12,747) and test (12,747). The arrival year is not a feature and is used only for the temporal check in Section 6.4.

## 3. Exploratory Data Analysis (RQ1)

All exploration, statistical tests and feature-selection scores use the training split only.

**Lead time** is the strongest numeric factor (Spearman correlation with the target 0.229). The median is 78 days for canceled bookings and 36 for kept ones. Bookings made at most 7 days ahead are canceled 8.6% of the time, compared with 40.5% for those made 181–365 days ahead. Price has a weaker relation: the median daily rate (`adr`) is 110 EUR for canceled and 95 EUR for kept bookings.

**Sales channel** shows the strongest association among the categorical features. Cramér's V with the target is 0.274 for `agent` and 0.222 for `market_segment`, followed by `country` (0.168) and `deposit_type` (0.163). Online travel agency (Online TA) bookings are canceled almost three times as often as corporate ones (Figure 1).

![Cancellation rate by deposit type, market segment, customer type and number of special requests](../figures/02_cancel_rate_categorical.png)

*Figure 1. Cancellation rate by deposit type, market segment, customer type and number of special requests (train).*

**Commitment and history** also matter. Guests with no special requests cancel 33.6% of the time, and those with four requests 9.3%. Guests whose previous bookings were all canceled cancel again in 97.7% of cases (n = 736). Non-refundable bookings are canceled 94.7% of the time (n = 698). This is counter-intuitive and probably reflects agency or group blocks rather than individual guests.

**Seasonality** depends on the hotel. The Resort Hotel ranges from 13.4% in January to 33.1% in August, while the City Hotel stays between 26% and 34% all year.

We tested these relations at α = 0.05:

- **Chi-square:** all 12 categorical and binary features tested are associated with cancellation (p < 0.001).
- **One-way ANOVA:** mean lead time differs between market segments (F = 1039.8, p < 0.001). A Kruskal–Wallis test confirms this (H = 7376.8, p < 0.001), which matters because lead time is skewed.
- **ANOVA F-test and Mann–Whitney U:** 13 of 15 numeric features differ between canceled and kept bookings. Day of month (p = 0.16) and week number (p = 0.45) do not. These tests detect overall shifts, so they can miss a seasonal pattern.

With a sample this large, even weak effects are significant, so we rely mainly on effect sizes.

**Answer to RQ1.** The factors most strongly associated with cancellation are lead time, sales channel, country, deposit type, cancellation history, special requests and price. No numeric feature has a correlation above 0.23 in absolute value, so the signal is spread over many features.

## 4. Feature Engineering and Selection

We created ten features, each computed from a single booking row, so they cannot carry information between splits:

- **Stay and party:** `total_nights`, `weekend_share`, `total_guests`, `has_kids`
- **Price:** `adr_per_person`, `stay_value` (daily rate × nights)
- **Behavior:** `prev_cancel_ratio`, `has_special_request`, `is_last_minute` (lead time ≤ 7 days)
- **Season:** `arrival_season`

`stay_value` has the highest mutual information with the target of all features (0.043).

We then removed five columns for low signal or redundancy. `arrival_date_week_number` nearly duplicates the month (Spearman 0.995), and `distribution_channel` overlaps with `market_segment` (Cramér's V 0.65). `babies` and `stays_in_weekend_nights` are covered by the new features, and `arrival_date_day_of_month` showed almost no signal. This gives an **engineered set of 30 features** (25 + 10 − 5), which we compare with the **raw set of 25**.

We also tested PCA. It needs 25 components to keep 90% of the variance of the 98 encoded columns, and the first two explain only 25.8%. We did not use it, because the components are hard to interpret and the compression is moderate.

## 5. Modeling

### 5.1 Setup

We compared logistic regression, k-nearest neighbors (KNN), a decision tree, a random forest and histogram-based gradient boosting. Each model is a scikit-learn pipeline, so encoders and scalers are fitted on training data only, including inside each cross-validation fold. Logistic regression and KNN use one-hot encoding, a log transform of skewed columns and standard scaling. Tree-based models use ordinal encoding without scaling.

The main metric is **PR-AUC** (average precision), which measures how well a model ranks cancellations above kept bookings. A random model scores about 0.2775, the cancellation rate. Accuracy is misleading here, because always predicting "not canceled" already gives 72%.

### 5.2 Class imbalance

We compared no handling, class weights and random undersampling on logistic regression, random forest and boosting. Neither technique improved PR-AUC. For boosting it was 0.753 with no handling, 0.751 with class weights and 0.746 with undersampling. Once the decision threshold was tuned, all three gave an F1 of about 0.69. We therefore trained on the original class distribution and handled the imbalance through the threshold.

### 5.3 Tuning and model selection

We tuned each model with a randomized search on the training set, using 5-fold stratified cross-validation (3-fold for KNN) and 8–30 trials per model. The table shows validation results on the raw features.

| Model | Default PR-AUC | Tuned PR-AUC | Tuned ROC-AUC | Tuned F1* | Train–validation gap (PR-AUC) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.669 | 0.671 | 0.842 | 0.645 | −0.008 |
| KNN | 0.645 | 0.676 | 0.836 | 0.632 | 0.017 |
| Decision tree | 0.453 | 0.705 | 0.861 | 0.653 | 0.025 |
| Random forest | 0.746 | 0.758 | 0.883 | 0.691 | 0.186 |
| **Gradient boosting** | **0.753** | **0.765** | **0.889** | **0.697** | 0.088 |

\*At each model's F1-optimal validation threshold.

Tuning mattered most for the decision tree. Without limits it memorized the training data (train PR-AUC 0.9999, validation 0.453), and restricting its depth and leaf size largely fixed this.

We selected the final model from all ten candidates (five models × two feature sets) by validation PR-AUC. A lead counted as real only if it was at least 0.005 and the 95% interval from a paired bootstrap (1,000 resamples) excluded zero. Ties went to the raw features.

Gradient boosting on raw features led with 0.7646. It beat the raw random forest by 0.007 (95% CI 0.002 to 0.012) and tied only with its own engineered version (0.7605). The **selected model is gradient boosting on the 25 raw features**, with learning rate 0.068, 351 iterations, up to 76 leaves per tree, at least 23 samples per leaf and L2 = 2.34.

## 6. Results

### 6.1 Effect of the engineered features (RQ2)

![Difference in validation PR-AUC between engineered and raw features for each model](../results/figures/fig_rq2_engineered_minus_raw.png)

*Figure 2. Change in validation PR-AUC when the engineered set replaces the raw set, with 95% bootstrap intervals.*

**Answer to RQ2.** The engineered set helps only logistic regression, which improves by **0.016 PR-AUC** (0.671 to 0.688; 95% CI 0.010 to 0.023). KNN and the decision tree show no clear difference. Random forest is slightly worse (−0.007), and so is boosting (−0.004, below our 0.005 threshold). A likely reason is that tree ensembles already learn interactions such as price × nights from the original columns.

In a separate cross-validation check, feature selection alone changed PR-AUC by about 0.001, so the gain comes from the new features.

### 6.2 Final test performance

We fixed the model and its threshold before using the test set, and evaluated it there once. The threshold of 0.375 maximizes F1 on validation.

| Data | PR-AUC | ROC-AUC | F1 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.765 | 0.889 | 0.697 | 0.653 | 0.748 |
| **Test** | **0.765** | **0.892** | **0.695** | **0.650** | **0.747** |
| 2017 (trained on 2015–2016) | 0.652 | 0.803 | 0.578 | 0.661 | 0.513 |

The test PR-AUC has a 95% bootstrap interval of 0.753 to 0.778. Test and validation scores are almost equal, so there is no sign that model selection overfitted the validation set. The model caught 2,641 of 3,537 cancellations, missed 896 and raised 1,425 false alarms among 9,210 kept bookings (Figure 3).

![Precision-recall curve, ROC curve and confusion matrix on the test set](../results/figures/fig_final_test_evaluation.png)

*Figure 3. Final model on the test set: precision-recall curve, ROC curve and confusion matrix.*

### 6.3 Choosing a threshold

The best threshold depends on what each error costs the hotel. If a missed cancellation costs as much as a false alarm, the cost-minimizing threshold on validation is 0.50 (recall 0.63, precision 0.72). If it costs three times as much, the threshold falls to 0.24 (recall 0.87, precision 0.57). The value of 0.375 is a neutral starting point.

### 6.4 Generalization to a later year

We refitted the selected model on 2015–2016 arrivals (53,873 bookings) and evaluated it on 2017 arrivals (31,105), keeping the same hyperparameters and threshold. ROC-AUC fell from 0.892 to 0.803, so the ranking itself got worse. The cancellation rate rose from 25.3% to 32.1%, yet the model flagged only 24.9% of the 2017 bookings, and recall fell to 0.51.

The random split therefore overestimates performance on future bookings. Even the 2017 result may be slightly optimistic, because the hyperparameters and threshold were chosen on splits that included 2017 bookings.

### 6.5 What the model relies on

We measured permutation importance on validation, as the drop in PR-AUC when one column is shuffled. The top features are `country` (0.158), `lead_time` (0.141), `agent` (0.126), `total_of_special_requests` (0.121) and `market_segment` (0.107), followed by `previous_cancellations` (0.063). These largely match the factors found in Section 3.

`country` ranks higher than its association with the target suggests. Portuguese guests make up 31% of bookings and cancel 35.9% of the time, against 19–20% for guests from the UK, France and Germany. Being a domestic guest is not the whole explanation, since guests from China (49.7%), Brazil (36.8%) and Italy (36.2%) cancel even more often.

Week number, which the engineered set drops, still contributes a little (0.019, rank 11 of 25). This may partly explain why boosting did slightly better on the raw features.

### 6.6 Error analysis

**Missed cancellations look like kept bookings.** Their average lead time is 65 days, the same as for correctly predicted kept bookings, while caught cancellations average 120 days. Two views of the misses are useful:

- **By rate,** the model is weakest where cancellations are rare. It misses 81% of cancellations among bookings made at most 7 days ahead, 72% among direct bookings and 60% among corporate ones.
- **By count,** most misses (64%) are Online TA bookings, because that segment is by far the largest. Direct bookings account for 21% of misses.

**False alarms look like typical cancellations.** They are mostly Online TA bookings (81%), made 100 days ahead on average and with few special requests.

The model is strongest on non-refundable bookings (recall 0.99) and groups (recall 0.90). Many of the remaining errors probably cannot be avoided with booking-time data alone, because these bookings resemble the opposite class.

## 7. Conclusions

**Answer to RQ3.** Gradient boosting gives the best PR-AUC, ROC-AUC and F1. Its train–validation gap (0.088) is moderate and less than half that of random forest (0.186). It generalizes very well to a random test split but only partly to a later year.

**Recommendations for a hotel**

1. Use the score to rank bookings by risk, for example to decide who receives a confirmation message.
2. Set the threshold from the hotel's own costs, starting from 0.375.
3. Retrain the model and recalibrate the threshold regularly on recent bookings.
4. Read a low score for a last-minute, direct or corporate booking as "rarely cancels", not "never cancels".

**Limitations**

- **Deduplication:** it removed 29% of the raw rows, mostly cancellations, and may have dropped real block bookings. The results describe the deduplicated data, not the hotels' full booking flow.
- **Remaining overlap:** 0.8% of test rows still share all 25 feature values with a training row. We expect the effect to be small but did not measure it.
- **Booking-time assumption:** we assume that `adr` and the number of special requests are known at booking. If they are updated later, the results are optimistic.
- **Non-refundable bookings:** the strong results on this group probably reflect how block reservations are recorded, not guest behavior.
- **Scope:** the data cover two hotels in one country, and model selection used a single validation split.

**Future work.** The first priority is to validate with rolling time windows instead of a random split. Other useful steps are calibrating the probabilities, trying models with native handling of categories (CatBoost, LightGBM), explaining individual predictions with SHAP, and adding data on agencies, events and holidays. A further model could predict when a cancellation will happen, since late ones cost more.

## Reference

[1] Antonio, N., de Almeida, A., and Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. Data: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
