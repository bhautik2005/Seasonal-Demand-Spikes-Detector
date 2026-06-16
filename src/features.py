
"""
features.py
===========

Feature engineering stage for Seasonal Demand Spike Detector.

Responsibilities
----------------
1. Load cleaned monthly dataset.
2. Validate required schema.
3. Generate explicit calendar features.
4. Generate cyclical seasonal encodings.
5. Generate lag-based demand features.
6. Generate rolling statistical indicators.
7. Generate trend indicators.
8. Remove invalid rows caused by lag creation.
9. Save engineered dataset.

Run:
    python src/features.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger("features")


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_sales.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "feature_data.csv"
)


# --------------------------------------------------
# Schema
# --------------------------------------------------

REQUIRED_COLUMNS = [
    "DATE",
    "ITEM TYPE",
    "TOTAL_DEMAND",
]


TARGET = "TOTAL_DEMAND"

GROUP_COL = "ITEM TYPE"


# --------------------------------------------------
# Exception
# --------------------------------------------------

class FeatureEngineeringError(Exception):
    pass


# --------------------------------------------------
# Loader
# --------------------------------------------------

def load_dataset(
    path: Path
) -> pd.DataFrame:

    logger.info("Loading cleaned dataset")

    if not path.exists():
        raise FeatureEngineeringError(
            f"File not found: {path}"
        )

    try:
        df = pd.read_csv(
            path,
            parse_dates=["DATE"]
        )

    except Exception as exc:
        raise FeatureEngineeringError(
            "Failed reading dataset"
        ) from exc

    if df.empty:
        raise FeatureEngineeringError(
            "Dataset contains no rows."
        )

    logger.info(
        "Loaded %d rows",
        len(df)
    )

    return df


# --------------------------------------------------
# Validation
# --------------------------------------------------

def validate_schema(
    df: pd.DataFrame
):

    missing = [
        c
        for c
        in REQUIRED_COLUMNS
        if c not in df.columns
    ]

    if missing:
        raise FeatureEngineeringError(
            f"Missing columns: {missing}"
        )

    logger.info(
        "Schema validation passed."
    )


# --------------------------------------------------
# Sort
# --------------------------------------------------

def sort_dataset(
    df: pd.DataFrame
):

    df = (
        df
        .sort_values(
            [
                GROUP_COL,
                "DATE"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    return df


# --------------------------------------------------
# Calendar Features
# --------------------------------------------------

def create_time_features(
    df: pd.DataFrame
):

    logger.info(
        "Generating calendar features"
    )

    df["YEAR_NUM"] = (
        df["DATE"]
        .dt
        .year
    )

    df["MONTH_NUM"] = (
        df["DATE"]
        .dt
        .month
    )

    df["QUARTER"] = (
        df["DATE"]
        .dt
        .quarter
    )

    df["MONTH_SIN"] = np.sin(
        2
        *
        np.pi
        *
        df["MONTH_NUM"]
        /
        12
    )

    df["MONTH_COS"] = np.cos(
        2
        *
        np.pi
        *
        df["MONTH_NUM"]
        /
        12
    )

    df["IS_YEAR_START"] = (
        df["MONTH_NUM"] == 1
    ).astype(int)

    df["IS_YEAR_END"] = (
        df["MONTH_NUM"] == 12
    ).astype(int)

    return df


# --------------------------------------------------
# Lag Features
# --------------------------------------------------

def create_lag_features(
    df: pd.DataFrame
):

    logger.info(
        "Generating lag features"
    )

    grouped = (
        df.groupby(
            GROUP_COL
        )
    )

    df["lag_1_month"] = (
        grouped[TARGET]
        .shift(1)
    )

    df["lag_3_months"] = (
        grouped[TARGET]
        .shift(3)
    )

    df["lag_6_months"] = (
        grouped[TARGET]
        .shift(6)
    )

    return df


# --------------------------------------------------
# Rolling Statistics
# --------------------------------------------------

def create_rolling_features(
    df: pd.DataFrame
):

    logger.info(
        "Generating rolling features"
    )

    grouped = (
        df.groupby(
            GROUP_COL
        )
    )

    df[
        "rolling_mean_3"
    ] = (
        grouped[TARGET]
        .transform(
            lambda x:
            x
            .shift(1)
            .rolling(
                3
            )
            .mean()
        )
    )

    df[
        "rolling_std_3"
    ] = (
        grouped[TARGET]
        .transform(
            lambda x:
            x
            .shift(1)
            .rolling(
                3
            )
            .std()
        )
    )

    df[
        "rolling_mean_6"
    ] = (
        grouped[TARGET]
        .transform(
            lambda x:
            x
            .shift(1)
            .rolling(
                6
            )
            .mean()
        )
    )

    return df


# --------------------------------------------------
# Trend Features
# --------------------------------------------------

def create_trend_features(
    df: pd.DataFrame
):

    logger.info(
        "Generating trend indicators"
    )

    df[
        "pct_change_1"
    ] = (
        df
        .groupby(
            GROUP_COL
        )[TARGET]
        .pct_change()
    )

    df[
        "expanding_mean"
    ] = (
        df
        .groupby(
            GROUP_COL
        )[TARGET]
        .transform(
            lambda x:
            x
            .expanding()
            .mean()
            .reset_index(
                level=0,
                drop=True
            )
        )
    )

    return df


# --------------------------------------------------
# Fill Feature Gaps
# --------------------------------------------------

def fill_feature_nulls(
    df: pd.DataFrame
):

    logger.info(
        "Handling lag null values"
    )

    numeric_cols = (
        df
        .select_dtypes(
            include=np.number
        )
        .columns
    )

    df[numeric_cols] = (
        df[numeric_cols]
        .replace(
            [
                np.inf,
                -np.inf
            ],
            np.nan
        )
    )

    grouped = (
        df.groupby(
            GROUP_COL
        )
    )

    df[numeric_cols] = (
        grouped[
            numeric_cols
        ]
        .transform(
            lambda x:
            x
            .ffill()
            .bfill()
        )
    )

    df[numeric_cols] = (
        df[numeric_cols]
        .fillna(0)
    )

    return df


# --------------------------------------------------
# Save
# --------------------------------------------------

def save_features(
    df: pd.DataFrame,
    path: Path
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        path,
        index=False
    )

    logger.info(
        "Saved features → %s",
        path
    )


# --------------------------------------------------
# Pipeline
# --------------------------------------------------

def run_pipeline():

    df = load_dataset(
        INPUT_PATH
    )

    validate_schema(
        df
    )

    df = sort_dataset(
        df
    )

    df = create_time_features(
        df
    )

    df = create_lag_features(
        df
    )

    df = create_rolling_features(
        df
    )

    df = create_trend_features(
        df
    )

    df = fill_feature_nulls(
        df
    )

    save_features(
        df,
        OUTPUT_PATH
    )

    logger.info(
        "Feature engineering completed."
    )

    return df


# --------------------------------------------------
# Entry
# --------------------------------------------------

def main():

    try:

        run_pipeline()

    except FeatureEngineeringError as exc:

        logger.error(
            str(exc)
        )

        sys.exit(
            1
        )

    except Exception:

        logger.exception(
            "Unexpected error"
        )

        sys.exit(
            1
        )


if __name__ == "__main__":

    main()

