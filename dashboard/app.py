 
"""
dashboard/app.py
================

Seasonal Demand Spike Dashboard

Run:
streamlit run dashboard/app.py
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ------------------------------------------------
# Config
# ------------------------------------------------

st.set_page_config(

    page_title=
    "Seasonal Demand Detector",

    layout="wide",

    initial_sidebar_state="expanded"
)


# ------------------------------------------------
# Theme
# ------------------------------------------------

st.markdown(
"""
<style>

.stApp{
background:#0e1117;
color:white;
}

.metric{
padding:12px;
border-radius:12px;
background:#161b22;
}

</style>
""",
unsafe_allow_html=True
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

CLEAN = (
ROOT
/
"data"
/
"processed"
/
"cleaned_sales.csv"
)

FORECAST = (
ROOT
/
"data"
/
"processed"
/
"forecast_output.csv"
)

HIST = (
ROOT
/
"data"
/
"processed"
/
"historical_spike_alerts.csv"
)

FUTURE = (
ROOT
/
"data"
/
"processed"
/
"future_spike_alerts.csv"
)


# ------------------------------------------------
# Load
# ------------------------------------------------

@st.cache_data

def load():

    clean = pd.read_csv(
        CLEAN,
        parse_dates=[
            "DATE"
        ]
    )

    forecast = pd.read_csv(
        FORECAST,
        parse_dates=[
            "DATE"
        ]
    )

    try:

        hist = pd.read_csv(
            HIST,
            parse_dates=[
                "DATE"
            ]
        )

    except:

        hist = pd.DataFrame()

    try:

        future = pd.read_csv(
            FUTURE,
            parse_dates=[
                "DATE"
            ]
        )

    except:

        future = pd.DataFrame()

    return (

        clean,

        forecast,

        hist,

        future

    )


(
clean,

forecast,

hist,

future

) = load()


# ------------------------------------------------
# Sidebar
# ------------------------------------------------

st.sidebar.title(
"Controls"
)

items = sorted(
clean[
"ITEM TYPE"
]
.unique()
)

selected = st.sidebar.multiselect(

"Item Categories",

items,

default=items

)

z = st.sidebar.slider(

"Spike Threshold",

1.0,

5.0,

2.5,

0.1

)

refresh = st.sidebar.button(
"Refresh"
)

if refresh:

    st.cache_data.clear()


clean = (

clean[
clean[
"ITEM TYPE"
]
.isin(
selected
)
]

)

forecast = (

forecast[
forecast[
"ITEM TYPE"
]
.isin(
selected
)
]

)


# ------------------------------------------------
# Header
# ------------------------------------------------

st.title(
"Seasonal Demand Spike Detector"
)

st.caption(
"Forecasting + Procurement Intelligence"
)


# ------------------------------------------------
# KPIs
# ------------------------------------------------

a, b, c, d = st.columns(
4
)

a.metric(

"Historical Records",

len(
clean
)

)

b.metric(

"Forecast Records",

len(
forecast
)

)

c.metric(

"Spike Alerts",

len(
future
)

)

d.metric(

"Categories",

len(
selected
)

)


# ------------------------------------------------
# Historical
# ------------------------------------------------

st.subheader(
"Historical Demand"
)

fig = px.line(

clean,

x="DATE",

y="TOTAL_DEMAND",

color="ITEM TYPE",

template="plotly_dark"

)

if len(
hist
):

    fig.add_trace(

        go.Scatter(

            x=
            hist[
                "DATE"
            ],

            y=
            hist[
                "TOTAL_DEMAND"
            ],

            mode="markers",

            marker=dict(

                color="red",

                size=10

            ),

            name="Historical Spike"

        )

    )

st.plotly_chart(

fig,

use_container_width=True

)


# ------------------------------------------------
# Forecast
# ------------------------------------------------

st.subheader(
"Forecast Horizon"
)

fig2 = go.Figure()

for item in selected:

    temp = (

        forecast[
            forecast[
                "ITEM TYPE"
            ]
            ==
            item
        ]

    )

    if len(
        temp
    ) == 0:

        continue

    fig2.add_trace(

        go.Scatter(

            x=temp[
                "DATE"
            ],

            y=temp[
                "PREDICTED_TOTAL_DEMAND"
            ],

            mode="lines",

            name=item

        )

    )

    fig2.add_trace(

        go.Scatter(

            x=temp[
                "DATE"
            ],

            y=temp[
                "UPPER_LIMIT"
            ],

            line=dict(
                width=0
            ),

            showlegend=False

        )

    )

    fig2.add_trace(

        go.Scatter(

            x=temp[
                "DATE"
            ],

            y=temp[
                "LOWER_LIMIT"
            ],

            fill="tonexty",

            line=dict(
                width=0
            ),

            showlegend=False

        )

    )

fig2.update_layout(

template="plotly_dark"

)

st.plotly_chart(

fig2,

use_container_width=True

)


# ------------------------------------------------
# Alerts
# ------------------------------------------------

st.subheader(
"High Demand Alerts"
)

if len(
future
):

    future = (

        future[
            future[
                "Z_SCORE"
            ]
            >=
            z
        ]

    )

    st.dataframe(

        future,

        use_container_width=True

    )

else:

    st.info(
        "No alerts"
    )


# ------------------------------------------------
# Downloads
# ------------------------------------------------

st.subheader(
"Exports"
)

col1, col2 = st.columns(
2
)

with col1:

    st.download_button(

        "Download Forecast",

        forecast.to_csv(
            index=False
        ),

        "forecast.csv"

    )

with col2:

    st.download_button(

        "Download Alerts",

        future.to_csv(
            index=False
        ),

        "alerts.csv"

    )


# ------------------------------------------------
# Footer
# ------------------------------------------------

st.caption(

"Seasonal Demand Forecast Dashboard"

)
 
