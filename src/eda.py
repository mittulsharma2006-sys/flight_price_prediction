"""
eda.py
------
Generates a few quick exploratory plots from data/flights.csv and saves
them to notebooks/ as PNGs, so you have something visual for a README or
a presentation.

Usage:
    python src/eda.py
"""

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = "data/flights.csv"
OUT_DIR = "notebooks"

sns.set_theme(style="whitegrid")


def main():
    df = pd.read_csv(DATA_PATH)

    # 1. Price distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Price"], bins=40, kde=True, color="#3b82f6")
    plt.title("Distribution of Flight Prices")
    plt.xlabel("Price (₹)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/price_distribution.png", dpi=120)
    plt.close()

    # 2. Average price by airline
    plt.figure(figsize=(9, 5))
    avg_by_airline = df.groupby("Airline")["Price"].mean().sort_values()
    avg_by_airline.plot(kind="barh", color="#10b981")
    plt.title("Average Price by Airline")
    plt.xlabel("Average Price (₹)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/price_by_airline.png", dpi=120)
    plt.close()

    # 3. Price vs days left (how last-minute booking affects price)
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df.sample(1500, random_state=1), x="Days_Left", y="Price",
                     alpha=0.4, color="#ef4444")
    plt.title("Price vs Days Left Before Departure")
    plt.xlabel("Days Left")
    plt.ylabel("Price (₹)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/price_vs_days_left.png", dpi=120)
    plt.close()

    print(f"Saved 3 plots to {OUT_DIR}/")


if __name__ == "__main__":
    main()
