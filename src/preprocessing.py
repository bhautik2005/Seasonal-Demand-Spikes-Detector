"""
preprocessing.py
=================
Raw data ingestion and cleaning stage of the Seasonal Demand Spike Detector
pipeline.

Responsibilities
----------------
1. Load the raw retail sales extract from ``data/raw/retail_sales.csv``.
2. Validate that all required columns are present.
3. Synthesize a true monthly timestamp (``DATE``) from ``YEAR`` + ``MONTH``.
4. Impute missing numeric values using time-aware forward/backward fills,
   computed independently per ``ITEM CODE`` series so that one item's gaps
   are never filled using another, unrelated item's history.
5. Compute the ``TOTAL_DEMAND`` target variable.
6. Aggregate the cleaned records to (``DATE``, ``ITEM TYPE``) granularity to
   build continuous monthly historical trajectories suitable for
   forecasting.
7. Persist the result to ``data/processed/cleaned_sales.csv``.

Run directly as a script:
    python src/preprocessing.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("preprocessing")

# ---------------------------------------------------------------------------
# Path configuration (resolved relative to the project root, i.e. one level
# above this file's parent ``src`` directory, so the script works regardless
# of the caller's current working directory).
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "retail_sales.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_sales.csv"

# ---------------------------------------------------------------------------
# Schema configuration
# ---------------------------------------------------------------------------
REQUIRED_COLUMNS = [
    "YEAR",
    "MONTH",
    "SUPPLIER",
    "ITEM CODE",
    "ITEM DESCRIPTION",
    "ITEM TYPE",
    "RETAIL SALES",
    "RETAIL TRANSFERS",
    "WAREHOUSE SALES",
]
NUMERIC_COLUMNS = ["RETAIL SALES", "RETAIL TRANSFERS", "WAREHOUSE SALES"]
GROUP_KEY_FOR_IMPUTATION = "ITEM CODE"


class PreprocessingError(Exception):
    """Raised when the preprocessing stage cannot complete successfully."""


def load_raw_data(path: Path) -> pd.DataFrame:
    """Load the raw retail sales CSV from disk.

    Parameters
    ----------
    path:
        Absolute path to the raw CSV file.

    Returns
    -------
    pandas.DataFrame
        The raw, unmodified dataset.

    Raises
    ------
    PreprocessingError
        If the file does not exist, is empty, or cannot be parsed.
    """
    logger.info("Loading raw data from %s", path)
    if not path.exists():
        raise PreprocessingError(f"Raw data file not found at: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise PreprocessingError(f"Raw data file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise PreprocessingError(f"Failed to parse raw data file: {path}") from exc

    if df.empty:
        raise PreprocessingError(f"Raw data file contains zero rows: {path}")

    logger.info("Loaded raw dataset with shape %s", df.shape)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Ensure all columns required by the downstream pipeline are present.

    Raises
    ------
    PreprocessingError
        If one or more required columns are missing.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise PreprocessingError(
            f"Raw data is missing required column(s): {missing}. "
            f"Found columns: {list(df.columns)}"
        )
    logger.info("Schema validation passed; all required columns present.")


def coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Force the sales/transfer/warehouse columns to numeric dtype.

    Any value that cannot be parsed as a number becomes ``NaN``, which is
    then handled by :func:`impute_missing_values`.
    """
    df = df.copy()
    for col in NUMERIC_COLUMNS:
        before_na = df[col].isna().sum()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        after_na = df[col].isna().sum()
        coerced = after_na - before_na
        if coerced > 0:
            logger.warning(
                "Column '%s' had %d non-numeric value(s) coerced to NaN.",
                col,
                coerced,
            )
    return df


def synthesize_date(df: pd.DataFrame) -> pd.DataFrame:
    """Construct a standardized monthly ``DATE`` column from YEAR and MONTH.

    The resulting column always points to the first day of the month
    (e.g. ``2020-01-01``) so that monthly periods sort and group cleanly.
    """
    df = df.copy()

    invalid_month_mask = ~df["MONTH"].between(1, 12)
    if invalid_month_mask.any():
        n_invalid = int(invalid_month_mask.sum())
        logger.warning(
            "Dropping %d row(s) with an out-of-range MONTH value.", n_invalid
        )
        df = df.loc[~invalid_month_mask].copy()

    try:
        df["DATE"] = pd.to_datetime(
            dict(year=df["YEAR"].astype(int), month=df["MONTH"].astype(int), day=1)
        )
    except (ValueError, TypeError) as exc:
        raise PreprocessingError(
            "Failed to synthesize DATE column from YEAR/MONTH."
        ) from exc

    df = df.sort_values(["DATE", "ITEM TYPE", GROUP_KEY_FOR_IMPUTATION]).reset_index(
        drop=True
    )
    logger.info(
        "Synthesized DATE column. Range: %s -> %s",
        df["DATE"].min().date(),
        df["DATE"].max().date(),
    )
    return df


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing numeric values using time-aware forward/backward fills.

    The fill is performed independently within each ``ITEM CODE`` group
    (after chronological sorting) so that gaps in one product's history are
    bridged using that same product's own neighboring observations. Any
    values that remain missing after the forward/backward fill (e.g. an
    item with zero non-null observations) are filled with 0, since a
    complete absence of sales data is treated as no recorded activity.
    """
    df = df.copy()
    total_missing_before = int(df[NUMERIC_COLUMNS].isna().sum().sum())

    if total_missing_before == 0:
        logger.info("No missing values detected in numeric columns.")
        return df

    logger.info(
        "Imputing %d missing numeric value(s) via per-item forward/backward fill.",
        total_missing_before,
    )

    df = df.sort_values(["DATE", GROUP_KEY_FOR_IMPUTATION])
    grouped = df.groupby(GROUP_KEY_FOR_IMPUTATION, group_keys=False)
    df[NUMERIC_COLUMNS] = grouped[NUMERIC_COLUMNS].apply(
        lambda g: g.ffill().bfill()
    )

    remaining_na = int(df[NUMERIC_COLUMNS].isna().sum().sum())
    if remaining_na > 0:
        logger.warning(
            "%d value(s) still missing after ffill/bfill (likely items with "
            "no observations at all); filling remaining gaps with 0.",
            remaining_na,
        )
        df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].fillna(0.0)

    logger.info("Missing value imputation complete.")
    return df


def calculate_target(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the TOTAL_DEMAND target column.

    ``TOTAL_DEMAND = RETAIL SALES + RETAIL TRANSFERS + WAREHOUSE SALES``
    """
    df = df.copy()
    df["TOTAL_DEMAND"] = (
        df["RETAIL SALES"] + df["RETAIL TRANSFERS"] + df["WAREHOUSE SALES"]
    )
    logger.info(
        "Computed TOTAL_DEMAND. Summary: mean=%.2f, min=%.2f, max=%.2f",
        df["TOTAL_DEMAND"].mean(),
        df["TOTAL_DEMAND"].min(),
        df["TOTAL_DEMAND"].max(),
    )
    return df


def aggregate_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned records to (DATE, ITEM TYPE) granularity.

    This rolls up the many SKU/supplier-level rows in the raw extract into
    a single continuous monthly trajectory per ITEM TYPE, which is the
    series the downstream forecasting models operate on.
    """
    df = df.copy()
    aggregated = (
        df.groupby(["DATE", "ITEM TYPE"], as_index=False)
        .agg(
            **{
                "RETAIL SALES": ("RETAIL SALES", "sum"),
                "RETAIL TRANSFERS": ("RETAIL TRANSFERS", "sum"),
                "WAREHOUSE SALES": ("WAREHOUSE SALES", "sum"),
                "TOTAL_DEMAND": ("TOTAL_DEMAND", "sum"),
                "N_ITEMS": ("ITEM CODE", "nunique"),
            }
        )
        .sort_values(["ITEM TYPE", "DATE"])
        .reset_index(drop=True)
    )
    logger.info(
        "Aggregated to monthly (DATE, ITEM TYPE) granularity: %d rows across "
        "%d item type(s).",
        len(aggregated),
        aggregated["ITEM TYPE"].nunique(),
    )
    return aggregated


def save_cleaned_data(df: pd.DataFrame, path: Path) -> None:
    """Persist the cleaned, aggregated dataset to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved cleaned dataset to %s (%d rows).", path, len(df))


def run_preprocessing(
    raw_path: Path = RAW_DATA_PATH, output_path: Path = CLEANED_DATA_PATH
) -> pd.DataFrame:
    """Execute the full preprocessing pipeline end-to-end.

    Returns
    -------
    pandas.DataFrame
        The cleaned, aggregated monthly dataset (also written to disk).
    """
    df = load_raw_data(raw_path)
    validate_schema(df)
    df = coerce_numeric_columns(df)
    df = synthesize_date(df)
    df = impute_missing_values(df)
    df = calculate_target(df)
    df = aggregate_monthly(df)
    save_cleaned_data(df, output_path)
    return df


def main() -> None:
    try:
        run_preprocessing()
    except PreprocessingError as exc:
        logger.error("Preprocessing failed: %s", exc)
        sys.exit(1)
    except Exception:  # noqa: BLE001 - top-level guard for unexpected errors
        logger.exception("Unexpected error during preprocessing.")
        sys.exit(1)


if __name__ == "__main__":
    main()