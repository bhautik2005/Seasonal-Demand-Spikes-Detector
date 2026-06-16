 
"""
train.py
========

Training pipeline for Seasonal Demand Spike Detector.

Models:
1. XGBoost Regressor (optimized)
2. Prophet benchmark model

Outputs:
models/
├── xgboost_model.pkl
├── label_encoder.pkl
├── feature_columns.pkl
├── prophet_models/
│     ├── BEER.pkl
│     └── WINE.pkl

Run:
python src/train.py
"""

from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from sklearn.model_selection import (
    RandomizedSearchCV,
    TimeSeriesSplit,
)

from sklearn.preprocessing import (
    LabelEncoder,
)

from xgboost import (
    XGBRegressor,
)

from prophet import (
    Prophet,
)


# ------------------------------------------------
# Logging
# ------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(name)s | "
        "%(message)s"
    ),
)

logger = logging.getLogger(
    "training"
)


# ------------------------------------------------
# Paths
# ------------------------------------------------

ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

INPUT = (
    ROOT
    / "data"
    / "processed"
    / "feature_data.csv"
)

MODEL_DIR = (
    ROOT
    / "models"
)

PROPHET_DIR = (
    MODEL_DIR
    / "prophet_models"
)

MODEL_PATH = (
    MODEL_DIR
    / "xgboost_model.pkl"
)

ENCODER_PATH = (
    MODEL_DIR
    / "label_encoder.pkl"
)

FEATURE_PATH = (
    MODEL_DIR
    / "feature_columns.pkl"
)


TARGET = (
    "TOTAL_DEMAND"
)


# ------------------------------------------------
# Exception
# ------------------------------------------------

class TrainingError(
    Exception
):
    pass


# ------------------------------------------------
# Loader
# ------------------------------------------------

def load_data():

    logger.info(
        "Loading features"
    )

    if not INPUT.exists():

        raise TrainingError(
            f"Missing file {INPUT}"
        )

    df = pd.read_csv(
        INPUT,
        parse_dates=[
            "DATE"
        ]
    )

    if df.empty:

        raise TrainingError(
            "No data available"
        )

    logger.info(
        "Loaded %d rows",
        len(df)
    )

    return df


# ------------------------------------------------
# Encode
# ------------------------------------------------

def encode_categories(
    df
):

    encoder = (
        LabelEncoder()
    )

    df[
        "ITEM_TYPE_ENC"
    ] = (
        encoder
        .fit_transform(
            df[
                "ITEM TYPE"
            ]
        )
    )

    MODEL_DIR.mkdir(
        exist_ok=True
    )

    with open(
        ENCODER_PATH,
        "wb"
    ) as f:

        pickle.dump(
            encoder,
            f
        )

    return (
        df,
        encoder
    )


# ------------------------------------------------
# Features
# ------------------------------------------------

def select_features(
    df
):

    cols = [

        "ITEM_TYPE_ENC",

        "YEAR_NUM",

        "MONTH_NUM",

        "QUARTER",

        "MONTH_SIN",

        "MONTH_COS",

        "lag_1_month",

        "lag_3_months",

        "lag_6_months",

        "rolling_mean_3",

        "rolling_std_3",

        "rolling_mean_6",

        "pct_change_1",

        "expanding_mean",

    ]

    missing = [
        x
        for x
        in cols
        if x not in df.columns
    ]

    if missing:

        raise TrainingError(
            missing
        )

    return cols


# ------------------------------------------------
# Split
# ------------------------------------------------

def split_data(
    df,
    features
):

    df = (
        df
        .sort_values(
            "DATE"
        )
    )

    split = int(
        len(df)
        * 0.80
    )

    train = (
        df.iloc[:split]
    )

    test = (
        df.iloc[split:]
    )

    X_train = (
        train[
            features
        ]
    )

    X_test = (
        test[
            features
        ]
    )

    y_train = (
        train[
            TARGET
        ]
    )

    y_test = (
        test[
            TARGET
        ]
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ------------------------------------------------
# Tune
# ------------------------------------------------

def tune_model(
    X,
    y
):

    logger.info(
        "Hyperparameter tuning"
    )

    params = {

        "n_estimators":

        [
            300,
            500,
            700,
            900
        ],

        "max_depth":

        [
            4,
            6,
            8,
            10
        ],

        "learning_rate":

        [
            0.01,
            0.03,
            0.05,
            0.1
        ],

        "subsample":

        [
            0.7,
            0.8,
            1
        ],

        "colsample_bytree":

        [
            0.7,
            0.8,
            1
        ],

        "min_child_weight":

        [
            1,
            3,
            5
        ],

        "gamma":

        [
            0,
            0.1,
            0.3
        ]

    }

    model = (
        XGBRegressor(

            objective="reg:squarederror",

            random_state=42,

            n_jobs=-1
        )
    )

    cv = (
        TimeSeriesSplit(
            n_splits=5
        )
    )

    search = (
        RandomizedSearchCV(

            estimator=model,

            param_distributions=params,

            n_iter=30,

            scoring="neg_root_mean_squared_error",

            cv=cv,

            verbose=2,

            n_jobs=-1,

            random_state=42
        )
    )

    search.fit(
        X,
        y
    )

    logger.info(
        "Best params %s",
        search.best_params_
    )

    return (
        search.best_estimator_
    )


# ------------------------------------------------
# Evaluate
# ------------------------------------------------

def evaluate(
    model,
    X,
    y
):

    pred = (
        model.predict(
            X
        )
    )

    mae = (
        mean_absolute_error(
            y,
            pred
        )
    )

    rmse = (
        np.sqrt(
            mean_squared_error(
                y,
                pred
            )
        )
    )

    r2 = (
        r2_score(
            y,
            pred
        )
    )

    logger.info(
        "MAE %.3f",
        mae
    )

    logger.info(
        "RMSE %.3f",
        rmse
    )

    logger.info(
        "R2 %.3f",
        r2
    )

    return pred


# ------------------------------------------------
# Save
# ------------------------------------------------

def save_model(
    model,
    features
):

    MODEL_DIR.mkdir(
        exist_ok=True
    )

    with open(
        MODEL_PATH,
        "wb"
    ) as f:

        pickle.dump(
            model,
            f
        )

    with open(
        FEATURE_PATH,
        "wb"
    ) as f:

        pickle.dump(
            features,
            f
        )

    logger.info(
        "Saved model"
    )


# ------------------------------------------------
# Prophet
# ------------------------------------------------

def train_prophet(
    df
):

    PROPHET_DIR.mkdir(
        exist_ok=True
    )

    categories = (
        df[
            "ITEM TYPE"
        ]
        .unique()
    )

    for item in categories:

        temp = (
            df[
                df[
                    "ITEM TYPE"
                ]
                ==
                item
            ]
            .copy()
        )

        if len(
            temp
        ) < 12:

            continue

        prophet_df = (
            temp[
                [
                    "DATE",
                    TARGET
                ]
            ]
            .rename(
                columns={
                    "DATE":"ds",
                    TARGET:"y"
                }
            )
        )

        model = Prophet(

            yearly_seasonality=True

        )

        model.fit(
            prophet_df
        )

        path = (
            PROPHET_DIR
            /
            f"{item}.pkl"
        )

        with open(
            path,
            "wb"
        ) as f:

            pickle.dump(
                model,
                f
            )

        logger.info(
            "Prophet saved %s",
            item
        )


# ------------------------------------------------
# Main
# ------------------------------------------------

def run():

    df = (
        load_data()
    )

    (
        df,
        _
    ) = (
        encode_categories(
            df
        )
    )

    features = (
        select_features(
            df
        )
    )

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = (
        split_data(
            df,
            features
        )
    )

    model = (
        tune_model(
            X_train,
            y_train
        )
    )

    evaluate(

        model,

        X_test,

        y_test
    )

    save_model(

        model,

        features
    )

    train_prophet(
        df
    )

    logger.info(
        "Training complete"
    )


def main():

    try:

        run()

    except Exception:

        logger.exception(
            "Training failed"
        )

        sys.exit(
            1
        )


if __name__ == "__main__":

    main()

