"""
08 — Forward Regime Validation

Evaluate whether today's filtered HMM regime
contains information about tomorrow's SPY risk.

Model training: 2016–2023
Evaluation:     2024–2026

All outcomes occur strictly after classification.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "spy_hmm_filtered.parquet"
OUTPUT = ROOT / "results" / "forward_regime_validation.csv"

df = pd.read_parquet(INPUT)
df["session_date"] = pd.to_datetime(df["session_date"])
df = df.sort_values("session_date").reset_index(drop=True)

# --------------------------------------------------
# 1. Construct next-day outcomes
# --------------------------------------------------

df["next_return"] = df["log_return"].shift(-1)

df["next_abs_return"] = df["next_return"].abs()

df["next_squared_return"] = df["next_return"] ** 2

df["next_loss_2pct"] = (
    df["next_return"] < -2.0
).astype(float)

# --------------------------------------------------
# 2. Restrict evaluation to the test period
# --------------------------------------------------

test = df.loc[
    (df["session_date"] >= "2024-01-01")
    & df["next_return"].notna()
].copy()

print("=" * 65)
print("FORWARD REGIME VALIDATION — OUT-OF-SAMPLE")
print("=" * 65)

print(f"\nEvaluation observations: {len(test):,}")
print(
    f"Date range: {test['session_date'].min().date()} "
    f"to {test['session_date'].max().date()}"
)

# --------------------------------------------------
# 3. Hard regime classification
# --------------------------------------------------

print("\nNEXT-DAY OUTCOMES BY TODAY'S HMM REGIME")

summary = (
    test.groupby("hmm_regime")
    .agg(
        observations=("next_return", "size"),
        mean_next_return=("next_return", "mean"),
        mean_abs_return=("next_abs_return", "mean"),
        mean_squared_return=("next_squared_return", "mean"),
        probability_loss_2pct=("next_loss_2pct", "mean")
    )
)

summary["probability_loss_2pct"] *= 100

print(summary.round(4).to_string())

# --------------------------------------------------
# 4. Compare high-volatility and low-volatility risk
# --------------------------------------------------

low = summary.loc[0]
high = summary.loc[1]

print("\nHIGH / LOW REGIME RISK RATIOS")

for metric in [
    "mean_abs_return",
    "mean_squared_return",
    "probability_loss_2pct"
]:
    denominator = low[metric]

    if denominator > 0:
        ratio = high[metric] / denominator
        print(f"{metric}: {ratio:.4f}x")
    else:
        print(f"{metric}: undefined (zero denominator)")

# --------------------------------------------------
# 5. Probability-weighted forward outcomes
# --------------------------------------------------

print("\nPROBABILITY-WEIGHTED NEXT-DAY OUTCOMES")

for regime, column in [
    (0, "p_low_filtered"),
    (1, "p_high_filtered")
]:
    w = test[column].to_numpy()
    w = w / w.sum()

    mean_abs = np.sum(
        w * test["next_abs_return"].to_numpy()
    )

    mean_squared = np.sum(
        w * test["next_squared_return"].to_numpy()
    )

    loss_probability = 100 * np.sum(
        w * test["next_loss_2pct"].to_numpy()
    )

    print(f"\nRegime {regime}:")
    print(f"  Mean next-day absolute return: {mean_abs:.4f}%")
    print(f"  Mean next-day squared return:  {mean_squared:.4f}")
    print(f"  Probability of loss >2%:      {loss_probability:.4f}%")

# --------------------------------------------------
# 6. Probability bins
# --------------------------------------------------

print("\nRISK BY FILTERED HIGH-REGIME PROBABILITY")

test["probability_bin"] = pd.cut(
    test["p_high_filtered"],
    bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
    include_lowest=True
)

probability_summary = (
    test.groupby("probability_bin", observed=True)
    .agg(
        observations=("next_return", "size"),
        mean_abs_return=("next_abs_return", "mean"),
        mean_squared_return=("next_squared_return", "mean"),
        probability_loss_2pct=("next_loss_2pct", "mean")
    )
)

probability_summary["probability_loss_2pct"] *= 100

print(probability_summary.round(4).to_string())

# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

summary.to_csv(OUTPUT)

print(f"\nSaved: {OUTPUT}")
