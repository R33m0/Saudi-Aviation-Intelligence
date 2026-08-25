from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# Page configuration
st.set_page_config(
    page_title="Saudi Aviation Intelligence",
    layout="wide"
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "passenger_random_forest.joblib"
DATA_PATH = PROJECT_ROOT / "processed" / "flights_clean.csv"


# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# Load cleaned aviation data
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


model = load_model()
data = load_data()

data["Date"] = pd.to_datetime(data["Date"])


# Header
st.title("Saudi Aviation Intelligence")

st.write(
    "Historical aviation analytics and passenger traffic prediction "
    "using Saudi aviation data."
)


# Top navigation
page = st.radio(
    "Navigation",
    ["Overview", "Passenger Traffic Prediction"],
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.header("Historical Aviation Overview")

    total_passengers = data["Total of Passengers"].sum()
    total_flights = data["Total of Flights"].sum()
    total_destinations = data["DESTINATION City"].nunique()

    start_date = data["Date"].min()
    end_date = data["Date"].max()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Passengers",
            f"{total_passengers / 1_000_000:.1f}M"
        )

    with col2:
        st.metric(
            "Total Flights",
            f"{total_flights:,.0f}"
        )

    with col3:
        st.metric(
            "Destinations",
            f"{total_destinations}"
        )

    with col4:
        st.metric(
            "Data Period",
            f"{start_date.year}–{end_date.year}"
        )


    monthly_passengers = (
        data.groupby("Date")["Total of Passengers"]
        .sum()
        .reset_index()
    )

    st.subheader("Passenger Traffic Over Time")

    st.line_chart(
        monthly_passengers,
        x="Date",
        y="Total of Passengers"
    )


# --------------------------------------------------
# PREDICTION PAGE
# --------------------------------------------------

elif page == "Passenger Traffic Prediction":

    st.header("Passenger Traffic Prediction")

    st.write(
        "Enter an aviation scenario to estimate passenger traffic "
        "using the trained Random Forest model."
    )


    side = st.selectbox(
        "Direction",
        ["IN", "OUT"]
    )


    flight_type = st.selectbox(
        "Flight Type",
        ["Domestic", "International"]
    )


    year = st.number_input(
        "Year",
        min_value=2021,
        max_value=2030,
        value=2025,
        step=1
    )


    month = st.selectbox(
        "Month",
        [
            "Jan", "Feb", "Mar", "Apr",
            "May", "Jun", "Jul", "Aug",
            "Sep", "Oct", "Nov", "Dec"
        ]
    )


    destinations = sorted(
        data["DESTINATION City"]
        .dropna()
        .unique()
        .tolist()
    )

    destination = st.selectbox(
        "Destination City",
        destinations,
        help="Destinations available in the historical training dataset."
    )


    total_flights_input = st.number_input(
        "Total Number of Flights",
        min_value=0,
        value=100,
        step=1
    )


    if st.button("Predict Passenger Traffic"):

        input_data = pd.DataFrame({
            "Side": [side],
            "Type": [flight_type],
            "Year": [year],
            "Month": [month],
            "DESTINATION City": [destination],
            "Total of Flights": [total_flights_input]
        })

        prediction = model.predict(input_data)[0]

        passengers_per_flight = (
            prediction / total_flights_input
            if total_flights_input > 0
            else 0
        )

        st.subheader("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                label="Estimated Passengers",
                value=f"{prediction:,.0f}"
            )

        with result_col2:
            st.metric(
                label="Estimated Passengers per Flight",
                value=f"{passengers_per_flight:,.1f}"
            )

        st.caption(
            f"{flight_type} | {side} | {destination} | "
            f"{month} {year} | {total_flights_input:,} flights"
        )