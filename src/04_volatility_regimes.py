"""
04 — Historical Volatility Regime Classification

Two-state benchmark using a training-only
75th-percentile volatility threshold.
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "spy_return_diagnostics.parquet"
OUTPUT = ROOT / "data" / "processed" / "spy_volatility_regimes.parquet"

df = pd.read_parquet(INPUT)
df["session_date"] = pd.to_datetime(df["session_date"])
df = df.sort_values("session_date").copy()

train_mask = df["session_date"] < "2024-01-01"
test_mask = ~train_mask

# Estimate threshold from training observations only
threshold = df.loc[train_mask, "vol_21d"].quantile(0.75)

# Classify days with an available volatility estimate
df["regime"] = pd.NA

valid = df["vol_21d"].notna()

df.loc[valid, "regime"] = (
    df.loc[valid, "vol_21d"] > threshold
).astype(int)

df["regime"] = df["regime"].astype("Int64")

print("=" * 60)
print("TWO-STATE VOLATILITY CLASSIFIER")
print("=" * 60)

print(f"\nTraining threshold: {threshold:.4f}%")

for label, mask in [
    ("TRAINING", train_mask),
    ("TESTING", test_mask),
]:
    subset = df.loc[mask & valid]

    print(f"\n{label} REGIME DISTRIBUTION")
    print(f"Observations: {len(subset):,}")

    counts = subset["regime"].value_counts().sort_index()

    for regime, count in counts.items():
        pct = 100 * count / len(subset)
        name = "Low volatility" if regime == 0 else "High volatility"
        print(f"Regime {regime} ({name}): {count:,} ({pct:.2f}%)")

print("\nRegime-specific daily return statistics:")
print(
    df.loc[valid]
      .groupby("regime")["log_return"]
      .agg(["count", "mean", "std", "min", "max"])
      .round(4)
      .to_string()
)

print("\nRegime transitions (entire sample):")

states = df.loc[valid, "regime"].astype(int)
transitions = pd.crosstab(
    states.shift(1),
    states,
    normalize="index"
)

print(transitions.round(4).to_string())

df.to_parquet(OUTPUT, index=False)

print(f"\nSaved: {OUTPUT}")
