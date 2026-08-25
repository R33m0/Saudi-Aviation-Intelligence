from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Saudi Aviation Intelligence",
    layout="wide"
)


# --------------------------------------------------
# Custom CSS
# --------------------------------------------------

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    h1 {
        font-size: 2.6rem !important;
        font-weight: 700 !important;
        margin-bottom: 0.4rem !important;
    }

    h2 {
        font-size: 1.8rem !important;
        margin-top: 1.2rem !important;
    }

    h3 {
        font-size: 1.3rem !important;
    }

    div[data-testid="stMetric"] {
        background-color: #f7f8fa;
        border: 1px solid #e4e7eb;
        border-radius: 12px;
        padding: 1rem;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.9rem;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.6rem;
        font-weight: 650;
    }

    div[role="radiogroup"] {
        gap: 0.5rem;
    }

    div[role="radiogroup"] label {
        background-color: #f3f4f6;
        border: 1px solid #dcdfe4;
        border-radius: 10px;
        padding: 0.55rem 1rem;
        cursor: pointer;
    }

    div[role="radiogroup"] label:hover {
        background-color: #eceef1;
    }

    div[data-testid="stButton"] button {
        border-radius: 10px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
    }

    div[data-baseweb="select"] > div {
        border-radius: 10px;
    }

    input {
        border-radius: 10px !important;
    }

    hr {
        margin-top: 1.2rem;
        margin-bottom: 1.2rem;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "passenger_random_forest.joblib"
DATA_PATH = PROJECT_ROOT / "processed" / "flights_clean.csv"


# --------------------------------------------------
# Load resources
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


model = load_model()
data = load_data()

data["Date"] = pd.to_datetime(data["Date"])


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("Saudi Aviation Intelligence")

st.write(
    "Historical aviation analytics and passenger traffic prediction "
    "using Saudi aviation data."
)


# --------------------------------------------------
# Navigation
# --------------------------------------------------

page = st.radio(
    "Navigation",
    ["Overview", "Passenger Traffic Prediction"],
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()


# --------------------------------------------------
# OVERVIEW PAGE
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
        y="Total of Passengers",
        use_container_width=True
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

    form_col1, form_col2 = st.columns(2)

    # --------------------------
    # Left column
    # --------------------------

    with form_col1:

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

    # --------------------------
    # Filter valid destinations
    # --------------------------

    valid_destinations = sorted(
        data.loc[
            data["Type"] == flight_type,
            "DESTINATION City"
        ]
        .dropna()
        .unique()
        .tolist()
    )

    # --------------------------
    # Right column
    # --------------------------

    with form_col2:

        month = st.selectbox(
            "Month",
            [
                "Jan", "Feb", "Mar", "Apr",
                "May", "Jun", "Jul", "Aug",
                "Sep", "Oct", "Nov", "Dec"
            ]
        )

        destination = st.selectbox(
            "Destination City",
            valid_destinations,
            help=(
                "Only destinations classified under the selected "
                "flight type in the historical dataset are shown."
            )
        )

        total_flights_input = st.number_input(
            "Total Number of Flights",
            min_value=1,
            value=100,
            step=1
        )

    st.write("")

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------

    if st.button(
        "Predict Passenger Traffic",
        use_container_width=True
    ):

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