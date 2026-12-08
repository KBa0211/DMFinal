# Data Dictionary (`clean_v1`)

Source files: `data/processed/train.csv` (59,484 rows), `val.csv` (12,747 rows), `test.csv` (12,747 rows).
Total columns in CSV: 27 (1 target, 1 temporal validation column, 25 model features).

## Target and Metadata Columns

| Column | Type | Role | Description |
| :--- | :--- | :--- | :--- |
| `is_canceled` | int64 | Target | Binary label: `1` if the booking was canceled (including no-shows), `0` otherwise |
| `arrival_date_year` | int64 | Metadata / Drift Check | Year of arrival (`2015`, `2016`, `2017`). Excluded from model features by default in `load_splits(drop_year=True)`. |

## Model Features (25 Total: 15 Numeric, 10 Categorical)

| Column | Type | Group | Train Unique | Description |
| :--- | :--- | :--- | :--- | :--- |
| `hotel` | string | Categorical | 2 | Hotel type (`City Hotel` or `Resort Hotel`). |
| `lead_time` | int64 | Numeric | 463 | Number of days between booking date and arrival date. |
| `arrival_date_month` | string | Categorical | 12 | Month of arrival (`January` to `December`). |
| `arrival_date_week_number` | int64 | Numeric | 53 | ISO week number of arrival date (1-53). |
| `arrival_date_day_of_month` | int64 | Numeric | 31 | Day of the month of arrival (1-31). |
| `stays_in_weekend_nights` | int64 | Numeric | 16 | Number of weekend nights (Saturday or Sunday) stayed or booked. |
| `stays_in_week_nights` | int64 | Numeric | 32 | Number of weekday nights (Monday to Friday) stayed or booked. |
| `adults` | int64 | Numeric | 13 | Number of adult guests. |
| `children` | int64 | Numeric | 5 | Number of children (4 missing values imputed with `0`). |
| `babies` | int64 | Numeric | 4 | Number of babies. |
| `meal` | string | Categorical | 5 | Booked meal package (`BB`, `HB`, `FB`, `SC`, `Undefined`). |
| `country` | string | Categorical | 16 | Guest country ISO code; missing filled with `"Unknown"`, rare categories beyond train Top-15 grouped into `"Other"`. |
| `market_segment` | string | Categorical | 7 | Market segment designation (`Online TA`, `Offline TA/TO`, `Direct`, `Groups`, `Corporate`, `Complementary`, `Aviation`; 2 rare `Undefined` rows outside train are handled by `OneHotEncoder(handle_unknown="ignore")`). |
| `distribution_channel` | string | Categorical | 5 | Booking distribution channel (`TA/TO`, `Direct`, `Corporate`, `GDS`, `Undefined`). |
| `is_repeated_guest` | int64 | Numeric (binary) | 2 | `1` if the guest previously stayed at the hotel, `0` otherwise. |
| `previous_cancellations` | int64 | Numeric | 14 | Number of previous bookings canceled by the customer. |
| `previous_bookings_not_canceled` | int64 | Numeric | 56 | Number of previous bookings completed without cancellation. |
| `reserved_room_type` | string | Categorical | 9 | Anonymized code of room type reserved by the guest. |
| `deposit_type` | string | Categorical | 3 | Deposit policy (`No Deposit`, `Non Refund`, `Refundable`). |
| `agent` | string | Categorical | 16 | Nominal travel agency ID cast to string; missing filled with `"NoAgent"`, rare IDs beyond train Top-15 grouped into `"Other"`. |
| `days_in_waiting_list` | int64 | Numeric | 119 | Days the booking remained on the waiting list before confirmation. |
| `customer_type` | string | Categorical | 4 | Booking contract type (`Transient`, `Transient-Party`, `Contract`, `Group`). |
| `adr` | float64 | Numeric | 7391 | Average Daily Rate in EUR (valid range in `clean_v1`: `0.0` to `510.0`). |
| `total_of_special_requests` | int64 | Numeric | 6 | Number of special requests submitted by the guest (0-5; assumed known at booking time, late additions noted in Limitations). |
| `has_company` | int64 | Numeric (binary) | 2 | Binary indicator derived before dropping `company`: `1` if a corporate company ID was present, `0` otherwise. |

## Removed Columns (6 Total)

| Column | Reason for Removal |
| :--- | :--- |
| `reservation_status` | Direct target leakage (final booking status: `Canceled`, `Check-Out`, `No-Show`). |
| `reservation_status_date` | Direct target leakage (date when the final status was recorded). |
| `assigned_room_type` | Post-booking leakage (finalized at check-in; mismatches drop cancel rate from 41.6% to 5.4%). |
| `required_car_parking_spaces` | Post-booking leakage (`> 0` spaces has 0.00% cancellations across 7,416 raw rows). |
| `booking_changes` | Post-booking leakage (accumulates up to arrival or cancellation). |
| `company` | 94.31% missing values; presence preserved via binary `has_company`. |