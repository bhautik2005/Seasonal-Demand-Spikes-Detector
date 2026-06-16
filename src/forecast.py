 
"""
forecast.py
===========

Generate future demand forecasts
using trained XGBoost models.

Outputs:
data/processed/forecast_output.csv

Run:
python src/forecast.py
"""

from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# -------------------------------------------------
# Logging
# -------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(
    "forecast"
)


# -------------------------------------------------
# Paths
# -------------------------------------------------

ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

FEATURE_FILE = (
    ROOT
    / "data"
    / "processed"
    / "feature_data.csv"
)

MODEL_FILE = (
    ROOT
    / "models"
    / "xgboost_model.pkl"
)

ENCODER_FILE = (
    ROOT
    / "models"
    / "label_encoder.pkl"
)

FEATURE_COL_FILE = (
    ROOT
    / "models"
    / "feature_columns.pkl"
)

OUTPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "forecast_output.csv"
)


# -------------------------------------------------
# Exception
# -------------------------------------------------

class ForecastError(
    Exception
):
    pass


# -------------------------------------------------
# Loader
# -------------------------------------------------

def load_dependencies():

    try:

        df = pd.read_csv(
            FEATURE_FILE,
            parse_dates=[
                "DATE"
            ]
        )

        with open(
            MODEL_FILE,
            "rb"
        ) as f:

            model = pickle.load(
                f
            )

        with open(
            ENCODER_FILE,
            "rb"
        ) as f:

            encoder = pickle.load(
                f
            )

        with open(
            FEATURE_COL_FILE,
            "rb"
        ) as f:

            cols = pickle.load(
                f
            )

        return (
            df,
            model,
            encoder,
            cols
        )

    except Exception as exc:

        raise ForecastError(
            str(exc)
        )


# -------------------------------------------------
# Feature Builder
# -------------------------------------------------

def build_future_features(
    history,
    item
):

    month = (
        history["month"]
        .month
    )

    row = {

        "YEAR_NUM":
        history["month"].year,

        "MONTH_NUM":
        month,

        "QUARTER":
        (
            month - 1
        )
        //
        3
        +
        1,

        "MONTH_SIN":
        np.sin(
            2
            *
            np.pi
            *
            month
            /
            12
        ),

        "MONTH_COS":
        np.cos(
            2
            *
            np.pi
            *
            month
            /
            12
        ),

        "ITEM_TYPE_ENC":
        item,

        "lag_1_month":
        history[
            "lag_1"
        ],

        "lag_3_months":
        history[
            "lag_3"
        ],

        "lag_6_months":
        history[
            "lag_6"
        ],

        "rolling_mean_3":
        history[
            "mean3"
        ],

        "rolling_std_3":
        history[
            "std3"
        ],

        "rolling_mean_6":
        history[
            "mean6"
        ],

        "pct_change_1":
        history[
            "pct"
        ],

        "expanding_mean":
        history[
            "expand"
        ],

    }

    return row


# -------------------------------------------------
# Recursive Forecast
# -------------------------------------------------

def recursive_forecast(
    df,
    model,
    encoder,
    cols,
    horizon=12
):

    logger.info(
        "Forecasting horizon=%d",
        horizon
    )

    output = []

    categories = (
        df[
            "ITEM TYPE"
        ]
        .unique()
    )

    for category in categories:

        temp = (
            df[
                df[
                    "ITEM TYPE"
                ]
                ==
                category
            ]
            .sort_values(
                "DATE"
            )
            .copy()
        )

        enc = int(
            encoder
            .transform(
                [
                    category
                ]
            )
            [0]
        )

        demand = (
            temp[
                "TOTAL_DEMAND"
            ]
            .tolist()
        )

        current = (
            temp[
                "DATE"
            ]
            .max()
        )

        for _ in range(
            horizon
        ):

            current = (
                current
                +
                pd.offsets.MonthBegin()
            )

            history = {

                "month":
                current,

                "lag_1":
                demand[-1],

                "lag_3":
                np.mean(
                    demand[-3:]
                ),

                "lag_6":
                np.mean(
                    demand[-6:]
                ),

                "mean3":
                np.mean(
                    demand[-3:]
                ),

                "mean6":
                np.mean(
                    demand[-6:]
                ),

                "std3":
                np.std(
                    demand[-3:]
                ),

                "pct":
                (
                    (
                        demand[-1]
                        -
                        demand[-2]
                    )
                    /
                    max(
                        demand[-2],
                        1
                    )
                ),

                "expand":
                np.mean(
                    demand
                )

            }

            row = (
                build_future_features(
                    history,
                    enc
                )
            )

            X = (
                pd.DataFrame(
                    [
                        row
                    ]
                )
            )

            X = X[
                cols
            ]

            pred = (
                float(
                    model.predict(
                        X
                    )[0]
                )
            )

            lower = (
                pred
                *
                0.90
            )

            upper = (
                pred
                *
                1.10
            )

            demand.append(
                pred
            )

            output.append({

                "DATE":
                current,

                "ITEM TYPE":
                category,

                "PREDICTED_TOTAL_DEMAND":
                round(
                    pred,
                    2
                ),

                "LOWER_LIMIT":
                round(
                    lower,
                    2
                ),

                "UPPER_LIMIT":
                round(
                    upper,
                    2
                )

            })

    return pd.DataFrame(
        output
    )


# -------------------------------------------------
# Save
# -------------------------------------------------

def save_output(
    df
):

    OUTPUT_FILE.parent.mkdir(
        exist_ok=True
    )

    df.to_csv(

        OUTPUT_FILE,

        index=False

    )

    logger.info(
        "Forecast saved"
    )


# -------------------------------------------------
# Main
# -------------------------------------------------

def run():

    (
        df,
        model,
        encoder,
        cols
    ) = (
        load_dependencies()
    )

    result = (
        recursive_forecast(

            df,

            model,

            encoder,

            cols,

            horizon=12

        )
    )

    save_output(
        result
    )

    print(
        result
        .head()
    )


def main():

    try:

        run()

    except Exception:

        logger.exception(
            "Forecast failed"
        )

        sys.exit(
            1
        )


if __name__ == "__main__":

    main()
 
