"""
app.py
------
Streamlit web UI for the flight price prediction model.

Run locally with:
    streamlit run app.py

Make sure you've already run, from the project root:
    python src/generate_data.py
    python src/train.py
so that models/flight_price_model.joblib exists.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# allow importing from src/ regardless of where streamlit is launched from
sys.path.insert(0, str(Path(__file__).parent / "src"))
from preprocess import build_features  # noqa: E402

MODEL_PATH = Path(__file__).parent / "models" / "flight_price_model.joblib"

st.set_page_config(page_title="Flight Price Predictor", page_icon="✈️", layout="centered")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("✈️ Flight Price Predictor")
st.caption("Estimate a flight ticket price from route, timing, and booking details.")

if model is None:
    st.error(
        "No trained model found at `models/flight_price_model.joblib`.\n\n"
        "Run these first, from the project root:\n\n"
        "```bash\npython src/generate_data.py\npython src/train.py\n```"
    )
    st.stop()

AIRLINES = [
    "IndiGo", "Air India", "Vistara", "SpiceJet",
    "GoAir", "AirAsia", "Emirates", "Qatar Airways",
]
CITIES = ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Chennai", "Hyderabad", "Cochin"]
ADDITIONAL_INFO = ["No info", "In-flight meal not included", "1 Long layover", "Business class"]

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        airline = st.selectbox("Airline", AIRLINES)
        source = st.selectbox("Source city", CITIES, index=0)
        destination = st.selectbox("Destination city", CITIES, index=1)
        date_of_journey = st.date_input("Date of journey")

    with col2:
        dep_hour = st.slider("Departure hour", 0, 23, 9)
        duration_hours = st.number_input(
            "Duration (hours)", min_value=0.5, max_value=24.0, value=2.5, step=0.5
        )
        total_stops = st.selectbox("Total stops", [0, 1, 2, 3])
        days_left = st.slider("Days left until departure", 1, 90, 21)

    additional_info = st.selectbox("Additional info", ADDITIONAL_INFO)

    submitted = st.form_submit_button("Predict price", use_container_width=True)

if submitted:
    if source == destination:
        st.warning("Source and destination can't be the same city — pick different cities.")
    else:
        row = pd.DataFrame([{
            "Airline": airline,
            "Source": source,
            "Destination": destination,
            "Date_of_Journey": date_of_journey.strftime("%Y-%m-%d"),
            "Dep_Hour": dep_hour,
            "Duration_Hours": duration_hours,
            "Total_Stops": total_stops,
            "Additional_Info": additional_info,
            "Days_Left": days_left,
        }])
        features = build_features(row)
        price = model.predict(features)[0]

        st.success(f"### Predicted price: ₹{price:,.0f}")

        st.markdown("---")
        st.subheader("What you entered")
        st.dataframe(row.drop(columns=["Date_of_Journey"]).assign(
            Date_of_Journey=date_of_journey.strftime("%Y-%m-%d")
        ), hide_index=True, use_container_width=True)

st.markdown("---")
st.caption(
    "Model: Gradient Boosting / Random Forest (whichever scored better at training time). "
    "Trained on synthetic data — swap in a real dataset in `data/flights.csv` for real-world accuracy."
)
