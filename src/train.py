"""
train.py
--------
Trains and compares two regression models (Random Forest, Gradient Boosting)
on the flight-price dataset, then saves the best-performing one (along with
its preprocessing pipeline) to models/flight_price_model.joblib.

Usage:
    python src/train.py
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from preprocess import CATEGORICAL_COLS, NUMERIC_COLS, build_features

DATA_PATH = "data/flights.csv"
MODEL_PATH = "models/flight_price_model.joblib"


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = build_features(df.drop(columns=["Price"]))
    y = df["Price"]
    return X, y


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            ("num", "passthrough", NUMERIC_COLS),
        ]
    )


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mape = mean_absolute_percentage_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"\n{name}")
    print(f"  MAE  : ₹{mae:,.0f}")
    print(f"  MAPE : {mape * 100:.2f}%")
    print(f"  R²   : {r2:.4f}")
    return mae


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=14, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.08, random_state=42
        ),
    }

    best_name, best_pipeline, best_mae = None, None, np.inf

    for name, model in candidates.items():
        pipeline = Pipeline(
            steps=[("preprocess", build_preprocessor()), ("model", model)]
        )
        pipeline.fit(X_train, y_train)
        mae = evaluate(name, pipeline, X_test, y_test)
        if mae < best_mae:
            best_name, best_pipeline, best_mae = name, pipeline, mae

    print(f"\nBest model: {best_name} (MAE ₹{best_mae:,.0f}) -> saving to {MODEL_PATH}")
    joblib.dump(best_pipeline, MODEL_PATH)

    # feature importance (only meaningful for tree models; best_name always is one here)
    model = best_pipeline.named_steps["model"]
    preprocessor = best_pipeline.named_steps["preprocess"]
    feature_names = preprocessor.get_feature_names_out()
    importances = pd.Series(model.feature_importances_, index=feature_names)
    print("\nTop 10 most important features:")
    print(importances.sort_values(ascending=False).head(10))


if __name__ == "__main__":
    main()
