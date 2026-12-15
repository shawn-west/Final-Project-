
import streamlit as st
import pandas as pd
import plotly.express as px
import json
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="NYC Taxi Demand Predictor",
    page_icon="🚕",
    layout="wide"
)

DATA_DIR = Path(__file__).parent / "Data"


# Load data
@st.cache_data
def load_data():
    df = pd.read_csv(
        DATA_DIR / "taxi_predictions.csv",
        parse_dates=["pickup_hour"]
    )

    lookup = pd.read_csv(
        DATA_DIR / "taxi_zone_lookup.csv"
    )

    df = df.merge(
        lookup,
        left_on="PULocationID",
        right_on="LocationID",
        how="left"
    )

    with open(DATA_DIR / "taxi_zones.geojson") as f:
        geojson = json.load(f)

    df["date"] = df["pickup_hour"].dt.date
    df["hour"] = df["pickup_hour"].dt.hour

    df["absolute_error"] = (
        df["demand"] - df["predicted_demand"]
    ).abs()

    return df, geojson


df, geojson = load_data()


# Header
st.title("NYC Taxi Demand Predictor 🚕 ")

st.markdown(
    "Using machine learning to forecast hourly taxi "
    "pickup demand across New York City."
)

st.caption(
    "Random Forest Regression | January 2025 | "
    "Held-out test predictions"
)


# Sidebar
st.sidebar.header("Demand Controls")

selected_date = st.sidebar.date_input(
    "Select date",
    value=df["date"].min(),
    min_value=df["date"].min(),
    max_value=df["date"].max()
)

selected_hour = st.sidebar.slider(
    "Select hour",
    min_value=0,
    max_value=23,
    value=17
)

view = st.sidebar.radio(
    "Map visualization",
    ["Predicted Demand", "Actual Demand", "Prediction Error"]
)

boroughs = st.sidebar.multiselect(
    "Filter boroughs",
    options=sorted(df["Borough"].dropna().unique()),
    default=sorted(df["Borough"].dropna().unique())
)


# Filter data
filtered = df[
    (df["date"] == selected_date) &
    (df["hour"] == selected_hour) &
    (df["Borough"].isin(boroughs))
].copy()

if filtered.empty:
    st.warning("No observations for the selected filters.")
    st.stop()


# Key performance indicators
total_predicted = filtered["predicted_demand"].sum()
total_actual = filtered["demand"].sum()

busiest_zone = filtered.loc[
    filtered["predicted_demand"].idxmax(), "Zone"
]

selected_mae = filtered["absolute_error"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Predicted Pickups",
    f"{total_predicted:,.0f}"
)

col2.metric(
    "Actual Pickups",
    f"{total_actual:,.0f}"
)

col3.metric(
    "Busiest Predicted Zone",
    busiest_zone
)

col4.metric(
    "Selected Hour MAE",
    f"{selected_mae:.2f}"
)

st.divider()


# Geographic heatmap
st.subheader("Geographic Taxi Demand")

color_options = {
    "Predicted Demand": "predicted_demand",
    "Actual Demand": "demand",
    "Prediction Error": "absolute_error"
}

color_column = color_options[view]

fig = px.choropleth_map(
    filtered,
    geojson=geojson,
    locations="PULocationID",
    featureidkey="properties.LocationID",
    color=color_column,
    color_continuous_scale="YlOrRd",
    range_color=(0, max(1, df[color_column].max())),
    map_style="carto-positron",
    zoom=9.5,
    center={"lat": 40.73, "lon": -73.94},
    opacity=0.75,
    hover_name="Zone",
    hover_data={
        "Borough": True,
        "predicted_demand": ":.1f",
        "demand": True,
        "absolute_error": ":.1f",
        "PULocationID": False
    },
    labels={
        "predicted_demand": "Predicted pickups",
        "demand": "Actual pickups",
        "absolute_error": "Absolute error"
    }
)

fig.update_layout(
    height=600,
    margin={"r": 0, "t": 0, "l": 0, "b": 0}
)

st.plotly_chart(fig, use_container_width=True)


# Top 10 zones
left, right = st.columns(2)

with left:
    st.subheader("Top 10 Predicted Pickup Zones")

    top_zones = filtered.nlargest(
        10, "predicted_demand"
    ).sort_values("predicted_demand")

    fig_top = px.bar(
        top_zones,
        x="predicted_demand",
        y="Zone",
        orientation="h",
        color="predicted_demand",
        color_continuous_scale="YlOrRd",
        labels={
            "predicted_demand": "Predicted Pickups",
            "Zone": "Taxi Zone"
        }
    )

    fig_top.update_layout(
        coloraxis_showscale=False,
        height=450
    )

    st.plotly_chart(fig_top, use_container_width=True)


# Hourly demand trends
with right:
    st.subheader("Daily Demand: Actual vs Predicted")

    daily = df[
        (df["date"] == selected_date) &
        (df["Borough"].isin(boroughs))
    ]

    hourly = daily.groupby("hour")[
        ["demand", "predicted_demand"]
    ].sum().reset_index()

    fig_trend = px.line(
        hourly,
        x="hour",
        y=["demand", "predicted_demand"],
        markers=True,
        labels={
            "hour": "Hour of Day",
            "value": "Taxi Pickups",
            "variable": "Series"
        }
    )

    fig_trend.update_layout(height=450)

    st.plotly_chart(fig_trend, use_container_width=True)


# Model performance
st.divider()
st.subheader("Machine Learning Performance")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Test MAE", "3.61")
m2.metric("Test RMSE", "11.50")
m3.metric("Test R²", "96.23%")
m4.metric("Cross-Validation MAE", "4.45")

comparison = pd.DataFrame({
    "Model": [
        "Persistence Baseline",
        "Linear Regression",
        "Random Forest"
    ],
    "MAE": [5.6049, 4.2264, 3.6058],
    "RMSE": [18.5314, 12.7326, 11.4966],
    "R²": [0.9020, 0.9538, 0.9623]
})

fig_comparison = px.bar(
    comparison,
    x="Model",
    y=["MAE", "RMSE"],
    barmode="group",
    title="Model Error Comparison"
)

st.plotly_chart(
    fig_comparison,
    use_container_width=True
)


# Feature importance
st.subheader("What Drives Model Predictions?")

importance = pd.DataFrame({
    "Feature": [
        "Previous Hour",
        "Previous Week",
        "Previous Day",
        "Hour of Day",
        "Pickup Location",
        "24-Hour Rolling Average",
        "Day of Week",
        "Weekend"
    ],
    "Importance": [
        0.809867,
        0.129219,
        0.036755,
        0.007382,
        0.006638,
        0.005411,
        0.004301,
        0.000426
    ]
})

fig_importance = px.bar(
    importance.sort_values("Importance"),
    x="Importance",
    y="Feature",
    orientation="h"
)

fig_importance.update_xaxes(tickformat=".0%")

st.plotly_chart(
    fig_importance,
    use_container_width=True
)

st.caption(
    "Feature importance measures predictive contribution, "
    "not causation."
)


# Prediction uncertainty
st.divider()
st.subheader("Prediction Uncertainty")

confidence = st.select_slider(
    "Historical error coverage",
    options=[0.80, 0.90, 0.95],
    value=0.90,
    format_func=lambda x: f"{x:.0%}"
)

error_margin = df["absolute_error"].quantile(confidence)

st.metric(
    "Historical Absolute Error Quantile",
    f"{error_margin:.1f} pickups"
)

uncertainty = filtered[
    ["Zone", "predicted_demand", "demand"]
].copy()

uncertainty["Lower Bound"] = (
    uncertainty["predicted_demand"] - error_margin
).clip(lower=0)

uncertainty["Upper Bound"] = (
    uncertainty["predicted_demand"] + error_margin
)

uncertainty = uncertainty.nlargest(
    10, "predicted_demand"
)

st.dataframe(
    uncertainty.round(2),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "These illustrative ranges use empirical errors from "
    "the held-out test period. They are not independently "
    "calibrated prediction intervals and do not guarantee "
    "coverage for future observations."
)


# Stakeholder recommendation
st.divider()
st.subheader("Stakeholder Recommendation")

st.markdown("""
Taxi fleet operators could use hourly demand forecasts
to identify high-demand locations and inform driver
allocation decisions.

Random Forest reduced mean absolute error by approximately
35.67% compared with the persistence baseline and 14.68%
compared with Linear Regression.

Historical demand, particularly demand from the previous
hour, was the strongest predictor.
""")


# Limitations
with st.expander("Methodology and Limitations"):
    st.markdown("""
    - Source: NYC TLC Yellow Taxi Trip Records, January 2025.
    - Training period: January 8–26, 2025.
    - Testing period: January 27–31, 2025.
    - Five-fold chronological cross-validation.
    - Predictions assume recent historical demand is available.
    - Recorded pickups do not measure unmet passenger demand.
    - Results may not generalize across seasons.
    - This dashboard explores precomputed test predictions,
      not live forecasts.
    """)

st.caption(
    "ECON 3916 | Statistics and Machine Learning | "
    "NYC Taxi Demand Prediction"
)
