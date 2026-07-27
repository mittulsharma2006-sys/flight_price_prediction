"""
preprocess.py
-------------
Feature engineering shared by both training and prediction, so the exact
same transformations are applied at train time and at inference time.
"""

import pandas as pd


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Date_of_Journey"] = pd.to_datetime(df["Date_of_Journey"])
    df["Journey_Day"] = df["Date_of_Journey"].dt.day
    df["Journey_Month"] = df["Date_of_Journey"].dt.month
    df["Journey_Weekday"] = df["Date_of_Journey"].dt.weekday
    df["Is_Weekend"] = (df["Journey_Weekday"] >= 5).astype(int)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the raw dataframe (same columns as data/flights.csv, minus Price)
    and returns a dataframe of model-ready features.
    """
    df = add_date_features(df)

    feature_cols = [
        "Airline",
        "Source",
        "Destination",
        "Dep_Hour",
        "Duration_Hours",
        "Total_Stops",
        "Additional_Info",
        "Days_Left",
        "Journey_Day",
        "Journey_Month",
        "Journey_Weekday",
        "Is_Weekend",
    ]
    return df[feature_cols]


CATEGORICAL_COLS = ["Airline", "Source", "Destination", "Additional_Info"]
NUMERIC_COLS = [
    "Dep_Hour",
    "Duration_Hours",
    "Total_Stops",
    "Days_Left",
    "Journey_Day",
    "Journey_Month",
    "Journey_Weekday",
    "Is_Weekend",
]
