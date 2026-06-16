 
"""
alerts.py
=========

Demand spike detection system.

Rules:
1. Historical anomaly detection
2. Forecast anomaly detection
3. Z-score analysis
4. Threshold:
       demand > mean + (2.5 * std)

Outputs:
historical_spike_alerts.csv
future_spike_alerts.csv

Run:
python src/alerts.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# -------------------------------------------------
# Logging
# -------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    )
)

logger = logging.getLogger(
    "alerts"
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

CLEAN_FILE = (
    ROOT
    / "data"
    / "processed"
    / "cleaned_sales.csv"
)

FORECAST_FILE = (
    ROOT
    / "data"
    / "processed"
    / "forecast_output.csv"
)

HIST_FILE = (
    ROOT
    / "data"
    / "processed"
    / "historical_spike_alerts.csv"
)

FUTURE_FILE = (
    ROOT
    / "data"
    / "processed"
    / "future_spike_alerts.csv"
)


# -------------------------------------------------
# Exception
# -------------------------------------------------

class AlertError(
    Exception
):
    pass


# -------------------------------------------------
# Loader
# -------------------------------------------------

def load_data():

    if not CLEAN_FILE.exists():

        raise AlertError(
            "Missing cleaned_sales.csv"
        )

    if not FORECAST_FILE.exists():

        raise AlertError(
            "Missing forecast_output.csv"
        )

    hist = pd.read_csv(
        CLEAN_FILE,
        parse_dates=[
            "DATE"
        ]
    )

    future = pd.read_csv(
        FORECAST_FILE,
        parse_dates=[
            "DATE"
        ]
    )

    return (
        hist,
        future
    )


# -------------------------------------------------
# Severity
# -------------------------------------------------

def severity(
    z
):

    if z >= 5:

        return "CRITICAL"

    if z >= 4:

        return "HIGH"

    if z >= 3:

        return "MEDIUM"

    return "LOW"


# -------------------------------------------------
# Historical
# -------------------------------------------------

def historical_alerts(
    df
):

    logger.info(
        "Detecting historical spikes"
    )

    output = []

    groups = (
        df
        .groupby(
            "ITEM TYPE"
        )
    )

    for item, temp in groups:

        mean = (
            temp[
                "TOTAL_DEMAND"
            ]
            .mean()
        )

        std = (
            temp[
                "TOTAL_DEMAND"
            ]
            .std()
        )

        threshold = (
            mean
            +
            (
                2.5
                *
                std
            )
        )

        temp[
            "Z_SCORE"
        ] = (

            (
                temp[
                    "TOTAL_DEMAND"
                ]
                -
                mean
            )

            /

            max(
                std,
                1
            )
        )

        temp[
            "THRESHOLD"
        ] = (
            threshold
        )

        temp[
            "SPIKE"
        ] = (

            temp[
                "TOTAL_DEMAND"
            ]

            >

            threshold

        )

        temp = (
            temp[
                temp[
                    "SPIKE"
                ]
            ]
        )

        if len(
            temp
        ):

            temp[
                "SEVERITY"
            ] = (
                temp[
                    "Z_SCORE"
                ]
                .apply(
                    severity
                )
            )

            temp[
                "MAGNITUDE"
            ] = (

                temp[
                    "TOTAL_DEMAND"
                ]

                -

                threshold

            )

            output.append(
                temp
            )

    if output:

        result = (
            pd.concat(
                output
            )
        )

    else:

        result = (
            pd.DataFrame()
        )

    return result


# -------------------------------------------------
# Forecast
# -------------------------------------------------

def future_alerts(
    hist,
    future
):

    logger.info(
        "Detecting future spikes"
    )

    rows = []

    categories = (
        future[
            "ITEM TYPE"
        ]
        .unique()
    )

    for item in categories:

        h = (
            hist[
                hist[
                    "ITEM TYPE"
                ]
                ==
                item
            ]
        )

        f = (
            future[
                future[
                    "ITEM TYPE"
                ]
                ==
                item
            ]
        )

        if len(
            h
        ) < 3:

            continue

        mean = (
            h[
                "TOTAL_DEMAND"
            ]
            .mean()
        )

        std = (
            h[
                "TOTAL_DEMAND"
            ]
            .std()
        )

        threshold = (
            mean
            +
            (
                2.5
                *
                std
            )
        )

        f[
            "SPIKE"
        ] = (

            f[
                "PREDICTED_TOTAL_DEMAND"
            ]

            >

            threshold

        )

        f = (
            f[
                f[
                    "SPIKE"
                ]
            ]
        )

        if len(
            f
        ):

            f[
                "Z_SCORE"
            ] = (

                (
                    f[
                        "PREDICTED_TOTAL_DEMAND"
                    ]
                    -
                    mean
                )

                /

                max(
                    std,
                    1
                )

            )

            f[
                "SEVERITY"
            ] = (
                f[
                    "Z_SCORE"
                ]
                .apply(
                    severity
                )
            )

            f[
                "SPIKE_MAGNITUDE"
            ] = (

                f[
                    "PREDICTED_TOTAL_DEMAND"
                ]

                -

                threshold

            )

            rows.append(
                f
            )

    if rows:

        return (
            pd.concat(
                rows
            )
        )

    return (
        pd.DataFrame()
    )


# -------------------------------------------------
# Save
# -------------------------------------------------

def save(
    hist,
    future
):

    HIST_FILE.parent.mkdir(
        exist_ok=True
    )

    hist.to_csv(
        HIST_FILE,
        index=False
    )

    future.to_csv(
        FUTURE_FILE,
        index=False
    )

    logger.info(
        "Alerts exported"
    )


# -------------------------------------------------
# Summary
# -------------------------------------------------

def print_summary(
    hist,
    future
):

    print(
        "\nHistorical Alerts:",
        len(
            hist
        )
    )

    print(
        "Forecast Alerts:",
        len(
            future
        )
    )

    if len(
        future
    ):

        print(

            future[

                [

                    "DATE",

                    "ITEM TYPE",

                    "PREDICTED_TOTAL_DEMAND",

                    "SEVERITY"

                ]

            ]

        )


# -------------------------------------------------
# Main
# -------------------------------------------------

def run():

    hist, future = (
        load_data()
    )

    hist_alert = (
        historical_alerts(
            hist
        )
    )

    future_alert = (
        future_alerts(
            hist,
            future
        )
    )

    save(

        hist_alert,

        future_alert

    )

    print_summary(

        hist_alert,

        future_alert

    )


def main():

    try:

        run()

    except Exception:

        logger.exception(
            "Alert pipeline failed"
        )

        sys.exit(
            1
        )


if __name__ == "__main__":

    main()
 
