# Error Analysis (Person C)

Source: `notebooks/04_final_evaluation.ipynb`, section 11. Final model: gradient boosting (raw features) at the validation-chosen threshold **0.375**.

These numbers describe the model's **test-set predictions**. The analysis came after the single test evaluation and changed nothing in the model or the threshold.

Files:
- `results/error_analysis_segments.csv`: errors by segment
- `results/error_profile.csv`: average booking characteristics per outcome
- `results/confident_errors.csv`: the 10 most confident misses and the 10 most confident false alarms

## Overall (test, 12,747 bookings)

| | Predicted kept | Predicted canceled |
| :--- | ---: | ---: |
| **Actually kept** (9,210) | 7,785 (TN) | 1,425 (FP, false alarms) |
| **Actually canceled** (3,537) | 896 (FN, missed) | 2,641 (TP, caught) |

- Recall is 0.747: 74.7% of cancellations are caught and 25.3% are missed.
- Precision is 0.650: 65% of flagged bookings really cancel.
- The false-alarm rate is 15.5% of kept bookings.

## Errors by segment

**Miss rate** is the share of a segment's cancellations that the model did not flag. **False-alarm rate** is the share of a segment's kept bookings that it wrongly flagged. Only segments with n ≥ 50 are shown.

| Segment | Value | n | Cancel rate | Recall | Precision | Miss rate | False-alarm rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hotel | City Hotel | 7,713 | 30.2% | 0.747 | 0.647 | 25.3% | 17.6% |
| Hotel | Resort Hotel | 5,034 | 24.0% | 0.746 | 0.654 | 25.4% | 12.4% |
| Market segment | Online TA | 7,658 | 35.3% | 0.788 | 0.648 | 21.2% | **23.3%** |
| Market segment | Offline TA/TO | 1,949 | 14.7% | 0.818 | 0.634 | 18.2% | 8.1% |
| Market segment | Groups | 621 | 29.6% | 0.897 | 0.813 | 10.3% | 8.7% |
| Market segment | Direct | 1,774 | 14.5% | 0.276 | 0.518 | **72.4%** | 4.4% |
| Market segment | Corporate | 610 | 14.1% | 0.395 | 0.586 | **60.5%** | 4.6% |
| Market segment | Complementary | 98 | 11.2% | 0.273 | 0.500 | **72.7%** | 3.4% |
| Deposit type | No Deposit | 12,603 | 27.0% | 0.737 | 0.638 | 26.3% | 15.5% |
| Deposit type | Non Refund | 136 | 97.1% | 0.992 | 0.978 | 0.8% | (n = 4 kept) |
| Customer type | Transient | 10,644 | 30.3% | 0.750 | 0.650 | 25.1% | 17.5% |
| Customer type | Transient-Party | 1,576 | 15.1% | 0.668 | 0.614 | 33.2% | 7.5% |
| Customer type | Contract | 469 | 13.2% | 0.903 | 0.691 | 9.7% | 6.1% |
| Lead time (days) | 0–7 | 2,620 | 8.2% | 0.192 | 0.672 | **80.8%** | 0.8% |
| Lead time (days) | 8–30 | 2,353 | 25.7% | 0.626 | 0.587 | 37.4% | 15.2% |
| Lead time (days) | 31–90 | 3,328 | 32.6% | 0.780 | 0.624 | 22.1% | 22.7% |
| Lead time (days) | 91–180 | 2,714 | 34.6% | 0.803 | 0.662 | 19.7% | 21.7% |
| Lead time (days) | 181–365 | 1,664 | 39.9% | 0.892 | 0.708 | 10.8% | **24.4%** |
| Lead time (days) | 365+ | 68 | 47.1% | 0.969 | 0.969 | 3.1% | 2.8% |
| Arrival season | Summer | 4,244 | 31.2% | 0.769 | 0.642 | 23.1% | 19.4% |
| Arrival season | Spring | 3,459 | 28.5% | 0.762 | 0.655 | 23.8% | 16.0% |
| Arrival season | Winter | 2,369 | 24.8% | 0.722 | 0.642 | 27.8% | 13.3% |
| Arrival season | Autumn | 2,675 | 23.9% | 0.700 | 0.666 | 30.0% | 11.1% |

## Who gets misclassified: average profile per outcome

| Outcome | n | Lead time (days) | ADR (EUR) | Special requests | Previous cancellations | Online TA share | Mean predicted risk |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP (caught cancellation) | 2,641 | 120.2 | 117.5 | 0.37 | 0.079 | 80.6% | 0.69 |
| **FN (missed cancellation)** | 896 | **65.5** | 115.4 | **0.99** | 0.017 | **64.1%** | 0.22 |
| **FP (false alarm)** | 1,425 | **100.2** | 120.5 | **0.55** | 0.011 | **81.1%** | 0.57 |
| TN (correctly kept) | 7,785 | 64.9 | 100.0 | 0.82 | 0.024 | 48.8% | 0.09 |

## Findings

1. **Missed cancellations look like kept bookings.** Their lead time (65 days) and special requests (0.99) are almost identical to correctly kept bookings (65 days, 0.82), and nothing like caught cancellations (120 days, 0.37). The model gives them a low risk (0.22 on average) because, from booking-time information, they really are low-risk bookings that happened to cancel.
2. **Last-minute cancellations are the blind spot.** Bookings made 0–7 days ahead cancel only 8.2% of the time, so the model flags almost none of them (2.3%) and misses 81% of the cancellations among them. The few it flags are mostly right (precision 0.67).
3. **Low-risk channels have high miss rates.** Direct (72%), Complementary (73%) and Corporate (60%) bookings cancel rarely (11–15%), so their cancellations are hard to spot. These segments also produce almost no false alarms (3–5%).
4. **False alarms come from the "typical canceller" profile.**
   - Online TA produces 81% of all false alarms and has the highest false-alarm rate (23%).
   - Long lead times (31–365 days) have false-alarm rates of 22–24%.
   - These guests book through an online agent months ahead with few special requests, exactly like most real cancellations, but then arrive.
5. **The model is strongest where the signal is strongest.**
   - Non-refundable deposits: recall 0.99, precision 0.98. These are probably agency or group blocks; see Person B's EDA.
   - Groups: recall 0.90, precision 0.81.
   - Contract customers: recall 0.90.
   - Bookings made more than a year ahead: recall 0.97.
6. **Both hotels are treated fairly in recall** (0.747 City vs 0.746 Resort). The City Hotel gets more false alarms (17.6% vs 12.4%), in line with its higher cancel rate.
7. **Errors are slightly more frequent in summer** (error rate 20.6% vs 15.6% in autumn). Summer is also the season with the highest cancel rate (31.2%).

## Most confident errors (`results/confident_errors.csv`)

- **The 10 missed cancellations with the lowest predicted risk (0.005–0.022)** come from low-risk channels:
  - Direct (4), Groups booked as Transient-Party at the Resort Hotel (2), Online TA (2), Offline TA/TO (1) and Corporate (1);
  - 6 of 10 have at least one special request (one has 5), and none has a previous cancellation or a non-refundable deposit;
  - lead times vary widely (1–283 days).

  Nothing in these bookings hints at a cancellation.
- **The 10 false alarms with the highest predicted risk (0.86–0.95)** are all alike: Online TA, Transient, No Deposit, **zero special requests**, mostly City Hotel (7 of 10) and mostly booked months ahead (7 of 10 with lead time > 100 days). On paper they match the strongest cancellation pattern in the data, and the model is confident, yet the guests arrived.

## Implications

- **Most errors cannot be fixed with booking-time data.** The misclassified bookings share the profile of the opposite class. Information that would separate them (booking changes, the actual reservation status) appears only after booking and was removed as leakage.
- **Practical use:**
  - A low score for a last-minute, direct or corporate booking means "rarely cancels", not "never cancels".
  - A high score for an Online TA booking made months ahead means "worth a confirmation message", not "certain to cancel".
- **Threshold choice by segment:** a hotel that cares most about Online TA false alarms can raise the threshold. One that cares about last-minute vacancies cannot fix those with the threshold alone, because the model ranks those cancellations low. The operating-point and cost tables (`results/final_operating_points.csv`, `results/final_cost_thresholds.csv`) show the trade-offs.

## Limitations

- **Non Refund deposits behave like near-certain cancellations** (97% in test). This probably reflects agency or group block reservations rather than individual guest behaviour (see Person B's EDA). The model's excellent results on this segment should not be read as "non-refundable guests cancel".
- **`adr` and `total_of_special_requests` are assumed to be known at booking time.** Prices can change and requests can be added later (see `PROJECT_CONTRACT.md`). If these values are recorded later in the real system, the model is slightly optimistic.
- **Performance drops on a later year** (`results/temporal_check.json`):
  - trained on 2015–2016 and evaluated on 2017, PR-AUC falls from 0.765 to 0.652 and recall at the fixed threshold falls from 0.75 to 0.51;
  - the cancel rate rose from 25.3% to 32.1%, so the segment patterns above may shift over time;
  - the model should be retrained and its threshold recalibrated regularly.
