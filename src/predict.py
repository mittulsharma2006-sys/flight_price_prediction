"""
predict.py
----------
Load the trained model and predict a price for a single flight.

Usage (interactive):
    python src/predict.py

Usage (as a library):
    from predict import predict_price
    price = predict_price(
        airline="Vistara", source="Delhi", destination="Mumbai",
        date_of_journey="2026-03-14", dep_hour=18,
        duration_hours=2.5, total_stops=0,
        additional_info="No info", days_left=21,
    )
"""

import joblib
import pandas as pd

from preprocess import build_features

MODEL_PATH = "models/flight_price_model.joblib"

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_price(
    airline: str,
    source: str,
    destination: str,
    date_of_journey: str,
    dep_hour: int,
    duration_hours: float,
    total_stops: int,
    additional_info: str,
    days_left: int,
) -> float:
    row = pd.DataFrame([{
        "Airline": airline,
        "Source": source,
        "Destination": destination,
        "Date_of_Journey": date_of_journey,
        "Dep_Hour": dep_hour,
        "Duration_Hours": duration_hours,
        "Total_Stops": total_stops,
        "Additional_Info": additional_info,
        "Days_Left": days_left,
    }])
    features = build_features(row)
    model = _get_model()
    return float(model.predict(features)[0])


def _interactive():
    print("=== Flight Price Predictor ===")
    airline = input("Airline (e.g. IndiGo, Air India, Vistara, Emirates): ").strip()
    source = input("Source city: ").strip()
    destination = input("Destination city: ").strip()
    date_of_journey = input("Date of journey (YYYY-MM-DD): ").strip()
    dep_hour = int(input("Departure hour (0-23): ").strip())
    duration_hours = float(input("Duration (hours): ").strip())
    total_stops = int(input("Total stops (0, 1, 2...): ").strip())
    additional_info = input("Additional info [No info]: ").strip() or "No info"
    days_left = int(input("Days left until departure: ").strip())

    price = predict_price(
        airline, source, destination, date_of_journey,
        dep_hour, duration_hours, total_stops, additional_info, days_left,
    )
    print(f"\nPredicted price: ₹{price:,.0f}")


if __name__ == "__main__":
    _interactive()
