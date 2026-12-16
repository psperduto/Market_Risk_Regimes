"""
03 — Historical Volatility Baseline
Exploratory analysis before fitting a regime threshold.
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_parquet(
    ROOT / "data" / "processed" / "spy_return_diagnostics.parquet"
)

df["session_date"] = pd.to_datetime(df["session_date"])

# Chronological training/test split
train = df[df["session_date"] < "2024-01-01"].copy()
test = df[df["session_date"] >= "2024-01-01"].copy()

print("=" * 60)
print("HISTORICAL VOLATILITY BASELINE")
print("=" * 60)

print(f"\nTraining observations: {len(train):,}")
print(f"Testing observations:  {len(test):,}")

print("\nTraining 21-day volatility quantiles:")
print(
    train["vol_21d"]
    .quantile([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    .round(3)
    .to_string()
)

print("\nTraining volatility by year:")
print(
    train.groupby(train["session_date"].dt.year)["vol_21d"]
    .agg(["mean", "median", "max"])
    .round(3)
    .to_string()
)

print("\nTest volatility by year:")
print(
    test.groupby(test["session_date"].dt.year)["vol_21d"]
    .agg(["mean", "median", "max"])
    .round(3)
    .to_string()
)
