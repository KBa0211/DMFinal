"""
features.py: feature engineering and feature selection (Person B).

Contract with Person C (see src/modeling_utils.py, feature_step("engineered")):
    build_feature_transformer() returns an sklearn transformer that
    - is fitted on TRAIN only (inside the model Pipeline / CV folds),
    - takes A's clean_v1 feature DataFrame (arrival_date_year already dropped),
    - returns a pandas DataFrame (new columns added, weak/redundant ones removed).

All choices below are justified in docs/feature_list.md and
notebooks/02_eda_features.ipynb (analysis done on train only).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# New features
# ---------------------------------------------------------------------------
MONTH_TO_SEASON = {
    "December": "Winter", "January": "Winter", "February": "Winter",
    "March": "Spring", "April": "Spring", "May": "Spring",
    "June": "Summer", "July": "Summer", "August": "Summer",
    "September": "Autumn", "October": "Autumn", "November": "Autumn",
}

NEW_NUMERIC_FEATURES = [
    "total_nights",          # weekend + week nights
    "total_guests",          # adults + children + babies
    "has_kids",              # 1 if children or babies > 0
    "adr_per_person",        # price per guest per night
    "stay_value",            # adr * total_nights (estimated booking value, EUR)
    "weekend_share",         # share of weekend nights in the stay
    "prev_cancel_ratio",     # previous_cancellations / all previous bookings
    "has_special_request",   # 1 if total_of_special_requests > 0
    "is_last_minute",        # 1 if lead_time <= 7 days
]
NEW_CATEGORICAL_FEATURES = ["arrival_season"]
NEW_FEATURES = NEW_NUMERIC_FEATURES + NEW_CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# Feature selection (decided on train in notebook 02, section 6)
# ---------------------------------------------------------------------------
# Removed because they are redundant with a kept feature or carry ~no signal:
SELECTED_DROP_COLS = [
    "arrival_date_week_number",   # re-codes arrival_date_month (Spearman 0.995); ANOVA p = 0.45
    "arrival_date_day_of_month",  # no relation to target (ANOVA p = 0.16, MI = 0.0016)
    "distribution_channel",       # redundant with market_segment (Cramer's V = 0.65)
    "babies",                     # 98.9% zeros (MI = 0.0003); kept inside total_guests / has_kids
    "stays_in_weekend_nights",    # fully covered by total_nights + weekend_share
]


def add_engineered_features(X):
    """Return a copy of X with the new features added (stateless, row-wise)."""
    X = X.copy()
    total_nights = X["stays_in_weekend_nights"] + X["stays_in_week_nights"]
    total_guests = X["adults"] + X["children"] + X["babies"]
    prev_total = X["previous_cancellations"] + X["previous_bookings_not_canceled"]

    X["total_nights"] = total_nights
    X["total_guests"] = total_guests
    X["has_kids"] = ((X["children"] + X["babies"]) > 0).astype(int)
    # clean_v1 guarantees total_guests > 0; clip is just a safety net
    X["adr_per_person"] = X["adr"] / total_guests.clip(lower=1)
    X["stay_value"] = X["adr"] * total_nights
    X["weekend_share"] = np.where(
        total_nights > 0, X["stays_in_weekend_nights"] / total_nights.clip(lower=1), 0.0
    )
    X["prev_cancel_ratio"] = np.where(
        prev_total > 0, X["previous_cancellations"] / prev_total.clip(lower=1), 0.0
    )
    X["has_special_request"] = (X["total_of_special_requests"] > 0).astype(int)
    X["is_last_minute"] = (X["lead_time"] <= 7).astype(int)
    X["arrival_season"] = X["arrival_date_month"].map(MONTH_TO_SEASON).astype(str)
    return X


class HotelFeatureTransformer(BaseEstimator, TransformerMixin):
    """Adds engineered features, then drops the columns removed by feature selection.

    Parameters
    ----------
    add_features : bool, default True
        Add the engineered features listed in NEW_FEATURES.
    drop_cols : list or None, default SELECTED_DROP_COLS
        Columns removed after feature engineering. Pass [] to keep everything
        (useful to measure the effect of feature selection separately).
    """

    def __init__(self, add_features=True, drop_cols=None):
        self.add_features = add_features
        self.drop_cols = drop_cols

    def _drop_list(self):
        return SELECTED_DROP_COLS if self.drop_cols is None else list(self.drop_cols)

    def fit(self, X, y=None):
        # Stateless: nothing is learned from the data, so there is no leakage risk.
        # We only remember the input/output column names for get_feature_names_out().
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.feature_names_out_ = np.asarray(self._transform(X.head(1)).columns, dtype=object)
        return self

    def _transform(self, X):
        out = add_engineered_features(X) if self.add_features else X.copy()
        to_drop = [c for c in self._drop_list() if c in out.columns]
        return out.drop(columns=to_drop)

    def transform(self, X):
        return self._transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

    def set_output(self, *, transform=None):
        # Output is always a pandas DataFrame; accept the call for API compatibility.
        return self


def build_feature_transformer(add_features=True, drop_cols=None):
    """Entry point used by Person C: feature_step("engineered")."""
    return HotelFeatureTransformer(add_features=add_features, drop_cols=drop_cols)


if __name__ == "__main__":
    from preprocessing import load_splits

    X_train, X_val, X_test, y_train, y_val, y_test = load_splits("data/processed")
    ft = build_feature_transformer().fit(X_train, y_train)
    Xt = ft.transform(X_train)
    print(f"Input features: {X_train.shape[1]} -> output features: {Xt.shape[1]}")
    print("Added:", NEW_FEATURES)
    print("Dropped:", SELECTED_DROP_COLS)
