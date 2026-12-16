"""
01 — SPY Daily Return Preparation

Construct daily close-to-close log returns from
the existing 30-minute SPY dataset.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "raw" / "spy_30min_returns.parquet"
OUTPUT = ROOT / "data" / "processed" / "spy_daily_returns.parquet"

# Load existing observations
df = pd.read_parquet(INPUT)

print("=" * 60)
print("SPY DAILY RETURN PREPARATION")
print("=" * 60)

print(f"\nOriginal dataset shape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")

# Ensure session dates are datetime objects
df["session_date"] = pd.to_datetime(df["session_date"])

# Sort observations chronologically within each session
df = df.sort_values(["session_date", "interval_30m"])

# Extract the final observed price of each session
daily = (
    df.groupby("session_date", as_index=False)
      .agg(close=("interval_close", "last"))
      .sort_values("session_date")
)

# Compute close-to-close log returns
daily["log_return"] = 100 * np.log(
    daily["close"] / daily["close"].shift(1)
)

daily = daily.dropna(subset=["log_return"]).reset_index(drop=True)

# Save the processed daily series
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
daily.to_parquet(OUTPUT, index=False)

print(f"\nDaily observations: {len(daily):,}")
print(f"Start date: {daily['session_date'].min().date()}")
print(f"End date:   {daily['session_date'].max().date()}")

print("\nDaily return statistics:")
print(daily["log_return"].describe().round(4).to_string())

print("\nMissing values:")
print(daily.isna().sum().to_string())

print("\nFirst five observations:")
print(daily.head().to_string(index=False))

print("\nLast five observations:")
print(daily.tail().to_string(index=False))

print(f"\nSaved to: {OUTPUT}")
