import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATASET_VERSION = "clean_v1"
RANDOM_STATE = 42
TARGET_COL = "is_canceled"

LEAKAGE_COLS = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "required_car_parking_spaces",
    "booking_changes",
]

DROP_COLS = LEAKAGE_COLS + ["company"]
HIGH_CARDINALITY_COLS = ["agent", "country"]
DEFAULT_LOG_COLS = ("lead_time", "stays_in_week_nights")


def load_raw_data(raw_path="data/raw/hotel_bookings.csv"):
    return pd.read_csv(raw_path)


def clean_data(df, return_stats=False):
    data = df.copy()

    data["has_company"] = data["company"].notna().astype(int)
    data = data.drop(columns=DROP_COLS)

    before_dedup = len(data)
    data = data.drop_duplicates().copy()
    duplicates_removed = int(before_dedup - len(data))

    total_guests = (
        data["adults"].fillna(0)
        + data["children"].fillna(0)
        + data["babies"].fillna(0)
    )
    zero_guest_rows = int((total_guests == 0).sum())
    neg_adr_rows = int((data["adr"] < 0).sum())
    extreme_adr_rows = int((data["adr"] > 1000).sum())
    adr_p999_after_dedup = round(float(data["adr"].quantile(0.999)), 2)

    valid_mask = (total_guests > 0) & (data["adr"] >= 0) & (data["adr"] <= 1000)
    before_invalid = len(data)
    data = data.loc[valid_mask].copy()
    invalid_removed = int(before_invalid - len(data))

    post_dedup_missing = {
        col: int(cnt) for col, cnt in data.isna().sum().items() if cnt > 0
    }

    data["children"] = data["children"].fillna(0).astype(int)
    data["country"] = data["country"].fillna("Unknown").astype(str)
    data["agent"] = data["agent"].apply(
        lambda x: "NoAgent" if pd.isna(x) else str(int(x))
    )
    data = data.reset_index(drop=True)

    if not return_stats:
        return data

    stats = {
        "exact_duplicates_removed": duplicates_removed,
        "after_dedup_rows": int(before_invalid),
        "zero_guest_rows_removed": zero_guest_rows,
        "negative_adr_rows_removed": neg_adr_rows,
        "extreme_adr_gt_1000_removed": extreme_adr_rows,
        "total_invalid_rows_removed": invalid_removed,
        "adr_p999_after_dedup": adr_p999_after_dedup,
        "dropped_leakage_columns": LEAKAGE_COLS,
        "dropped_high_missing_columns": ["company"],
        "post_dedup_missing_filled": post_dedup_missing,
    }
    return data, stats


def group_rare_categories(train_df, val_df, test_df, cols=HIGH_CARDINALITY_COLS, top_n=15):
    train_out = train_df.copy()
    val_out = val_df.copy()
    test_out = test_df.copy()

    for col in cols:
        top_categories = train_out[col].value_counts().head(top_n).index
        train_out[col] = train_out[col].where(train_out[col].isin(top_categories), "Other")
        val_out[col] = val_out[col].where(val_out[col].isin(top_categories), "Other")
        test_out[col] = test_out[col].where(test_out[col].isin(top_categories), "Other")

    return train_out, val_out, test_out


def build_data_summary(raw_df, clean_df, clean_stats, train_df, val_df, test_df):
    return {
        "dataset_version": DATASET_VERSION,
        "random_state": RANDOM_STATE,
        "raw": {
            "rows": int(len(raw_df)),
            "columns": int(raw_df.shape[1]),
            "target_counts": {
                str(k): int(v)
                for k, v in raw_df[TARGET_COL].value_counts().sort_index().items()
            },
            "cancel_rate": round(float(raw_df[TARGET_COL].mean()), 4),
            "missing_counts": {
                col: int(cnt) for col, cnt in raw_df.isna().sum().items() if cnt > 0
            },
            "missing_pct": {
                col: round(float(pct), 2)
                for col, pct in (raw_df.isna().mean() * 100).items()
                if pct > 0
            },
        },
        "cleaning": clean_stats,
        "cleaned": {
            "rows": int(len(clean_df)),
            "total_columns_in_csv": int(clean_df.shape[1]),
            "model_features_excluding_target_and_year": int(clean_df.shape[1] - 2),
            "target_counts": {
                str(k): int(v)
                for k, v in clean_df[TARGET_COL].value_counts().sort_index().items()
            },
            "cancel_rate": round(float(clean_df[TARGET_COL].mean()), 4),
        },
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "cancel_rate": round(float(train_df[TARGET_COL].mean()), 4),
            },
            "val": {
                "rows": int(len(val_df)),
                "cancel_rate": round(float(val_df[TARGET_COL].mean()), 4),
            },
            "test": {
                "rows": int(len(test_df)),
                "cancel_rate": round(float(test_df[TARGET_COL].mean()), 4),
            },
        },
        "temporal_drift_by_year": {
            str(year): {
                "bookings": int(grp[TARGET_COL].count()),
                "cancel_rate": round(float(grp[TARGET_COL].mean()), 4),
            }
            for year, grp in clean_df.groupby("arrival_date_year")
        },
    }


def create_and_save_splits(
    raw_path="data/raw/hotel_bookings.csv",
    processed_dir="data/processed",
    top_n=15,
):
    raw_df = load_raw_data(raw_path)
    clean_df, clean_stats = clean_data(raw_df, return_stats=True)

    train_df, temp_df = train_test_split(
        clean_df,
        test_size=0.30,
        stratify=clean_df[TARGET_COL],
        random_state=RANDOM_STATE,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df[TARGET_COL],
        random_state=RANDOM_STATE,
    )

    train_df, val_df, test_df = group_rare_categories(
        train_df, val_df, test_df, top_n=top_n
    )

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    summary = build_data_summary(
        raw_df, clean_df, clean_stats, train_df, val_df, test_df
    )
    with open(out_dir / "data_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return train_df, val_df, test_df, summary


def load_splits(processed_dir="data/processed", drop_year=True):
    in_dir = Path(processed_dir)
    train_df = pd.read_csv(in_dir / "train.csv", dtype={"agent": str, "country": str})
    val_df = pd.read_csv(in_dir / "val.csv", dtype={"agent": str, "country": str})
    test_df = pd.read_csv(in_dir / "test.csv", dtype={"agent": str, "country": str})

    cols_to_drop = [TARGET_COL] + (["arrival_date_year"] if drop_year else [])

    X_train = train_df.drop(columns=cols_to_drop)
    y_train = train_df[TARGET_COL]

    X_val = val_df.drop(columns=cols_to_drop)
    y_val = val_df[TARGET_COL]

    X_test = test_df.drop(columns=cols_to_drop)
    y_test = test_df[TARGET_COL]

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(X_train, scale_numeric=True, log_cols=None):
    categorical_features = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    numeric_features = [
        col for col in X_train.columns if col not in categorical_features
    ]

    log_features = [col for col in (log_cols or []) if col in numeric_features]
    plain_numeric = [col for col in numeric_features if col not in log_features]

    transformers = [
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features,
        )
    ]

    if log_features:
        log_steps = [
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))
        ]
        if scale_numeric:
            log_steps.append(("scale", StandardScaler()))
        transformers.append(("log_numeric", Pipeline(log_steps), log_features))

    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    transformers.append(("numeric", num_transformer, plain_numeric))

    return ColumnTransformer(transformers=transformers)


if __name__ == "__main__":
    train_df, val_df, test_df, summary = create_and_save_splits()
    print(
        f"Saved {summary['dataset_version']}: "
        f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )