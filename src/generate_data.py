"""
generate_data.py
----------------
Generates a realistic SYNTHETIC flight-booking dataset.

Real flight-price datasets (e.g. the popular Kaggle "Flight Price Prediction"
dataset) aren't downloadable in this environment, so this script builds a
dataset with the same structure and realistic price relationships, so the
rest of the pipeline (EDA, feature engineering, model training) works exactly
the way it would on real data.

If you have access to a real dataset (e.g. from Kaggle), just replace the
CSV produced here with yours -- as long as the column names match, nothing
else in the project needs to change.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RANDOM_SEED = 42
N_ROWS = 12000

np.random.seed(RANDOM_SEED)

AIRLINES = {
    "IndiGo": 1.00,
    "Air India": 1.15,
    "Vistara": 1.25,
    "SpiceJet": 0.95,
    "GoAir": 0.90,
    "AirAsia": 0.85,
    "Emirates": 1.60,
    "Qatar Airways": 1.55,
}

CITIES = ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Chennai", "Hyderabad", "Cochin"]

# base "difficulty"/demand multiplier per route (busier metro pairs cost a bit more)
ROUTE_PREMIUM = {
    ("Delhi", "Mumbai"): 1.05,
    ("Mumbai", "Delhi"): 1.05,
    ("Delhi", "Bangalore"): 1.10,
    ("Bangalore", "Delhi"): 1.10,
    ("Mumbai", "Bangalore"): 1.00,
}

ADDITIONAL_INFO = ["No info", "In-flight meal not included", "1 Long layover", "Business class"]


def random_date(start, end):
    delta = end - start
    return start + timedelta(days=np.random.randint(0, delta.days))


def generate_row():
    source, destination = np.random.choice(CITIES, size=2, replace=False)
    airline = np.random.choice(list(AIRLINES.keys()))
    airline_mult = AIRLINES[airline]

    journey_date = random_date(datetime(2025, 1, 1), datetime(2025, 12, 31))
    days_left = np.random.randint(1, 60)  # days between booking and departure

    total_stops = np.random.choice([0, 1, 2, 3], p=[0.35, 0.40, 0.20, 0.05])
    duration_hours = round(np.random.uniform(1, 4) + total_stops * np.random.uniform(1, 2.5), 2)

    dep_hour = np.random.randint(0, 24)
    is_weekend = journey_date.weekday() >= 5
    additional_info = np.random.choice(ADDITIONAL_INFO, p=[0.75, 0.12, 0.10, 0.03])

    # ---- price model (this is what the ML model will need to learn) ----
    base_price = 3000
    price = base_price * airline_mult
    price *= 1 + (0.35 * (1 / max(days_left, 1)) * 10)   # last-minute bookings cost more
    price *= 1 + total_stops * 0.08                       # more stops -> usually cheaper per hour but adds cost overall here
    price *= 1 + duration_hours * 0.03
    price *= 1.12 if is_weekend else 1.0
    price *= ROUTE_PREMIUM.get((source, destination), 1.0)
    price *= 1.20 if additional_info == "Business class" else 1.0
    price *= 1 + np.random.normal(0, 0.07)  # noise
    price = max(1500, round(price, -1))     # floor + round to nearest 10

    return {
        "Airline": airline,
        "Date_of_Journey": journey_date.strftime("%Y-%m-%d"),
        "Source": source,
        "Destination": destination,
        "Dep_Hour": dep_hour,
        "Duration_Hours": duration_hours,
        "Total_Stops": total_stops,
        "Additional_Info": additional_info,
        "Days_Left": days_left,
        "Price": int(price),
    }


def main():
    rows = [generate_row() for _ in range(N_ROWS)]
    df = pd.DataFrame(rows)
    out_path = "data/flights.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(df.head())


if __name__ == "__main__":
    main()
