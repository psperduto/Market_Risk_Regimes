"""
18 — Regime Probability and Realized Volatility Analysis

Empirical relationship between filtered Student-t HMM
high-regime probabilities and observed SPY volatility.

Descriptive analysis only; no forecasting claims.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/spy_student_t_hmm_filtered.parquet"
OUTPUT = ROOT / "results"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(INPUT)

df["session_date"] = pd.to_datetime(df["session_date"])
df = df.sort_values("session_date").reset_index(drop=True)

# --------------------------------------------------
# 1. Construct empirical volatility measures
# --------------------------------------------------

df["abs_return"] = df["log_return"].abs()
df["squared_return"] = df["log_return"] ** 2

df["realized_vol_21d"] = (
    df["log_return"]
    .rolling(window=21, min_periods=21)
    .std(ddof=1)
    * np.sqrt(252)
)

df["realized_vol_63d"] = (
    df["log_return"]
    .rolling(window=63, min_periods=63)
    .std(ddof=1)
    * np.sqrt(252)
)

df["year"] = df["session_date"].dt.year

df["p_high"] = df["t_p_high_filtered"]

print("=" * 70)
print("REGIME PROBABILITY AND REALIZED VOLATILITY")
print("=" * 70)

print(f"\nTotal observations: {len(df):,}")
print(
    f"Period: {df['session_date'].min().date()} "
    f"to {df['session_date'].max().date()}"
)

# --------------------------------------------------
# 2. Correlation analysis
# --------------------------------------------------

print("\n" + "=" * 70)
print("CORRELATION ANALYSIS")
print("=" * 70)

metrics = [
    "abs_return",
    "squared_return",
    "realized_vol_21d",
    "realized_vol_63d"
]

correlation_results = []

for metric in metrics:

    sample = df[["p_high", metric]].dropna()

    pearson = pearsonr(
        sample["p_high"],
        sample[metric]
    )

    spearman = spearmanr(
        sample["p_high"],
        sample[metric]
    )

    correlation_results.append({
        "metric": metric,
        "observations": len(sample),
        "pearson_r": pearson.statistic,
        "pearson_p": pearson.pvalue,
        "spearman_rho": spearman.statistic,
        "spearman_p": spearman.pvalue
    })

correlations = pd.DataFrame(correlation_results)

print(correlations.round(6).to_string(index=False))

correlations.to_csv(
    OUTPUT / "regime_probability_correlations.csv",
    index=False
)

# --------------------------------------------------
# 3. Probability bins
# --------------------------------------------------

bins = [0, 0.2, 0.4, 0.6, 0.8, 1.000001]

labels = [
    "0-20%",
    "20-40%",
    "40-60%",
    "60-80%",
    "80-100%"
]

df["probability_bin"] = pd.cut(
    df["p_high"],
    bins=bins,
    labels=labels,
    include_lowest=True,
    right=False
)

bin_summary = (
    df.groupby(
        "probability_bin",
        observed=True
    )
    .agg(
        observations=("log_return", "size"),
        mean_high_probability=("p_high", "mean"),
        mean_return=("log_return", "mean"),
        mean_absolute_return=("abs_return", "mean"),
        daily_return_std=("log_return", "std"),
        mean_realized_vol_21d=("realized_vol_21d", "mean"),
        median_realized_vol_21d=("realized_vol_21d", "median"),
        mean_realized_vol_63d=("realized_vol_63d", "mean"),
        prob_abs_return_gt_2pct=(
            "abs_return",
            lambda x: np.mean(x > 2)
        ),
        prob_loss_gt_2pct=(
            "log_return",
            lambda x: np.mean(x < -2)
        )
    )
    .reset_index()
)

bin_summary["annualized_return_std"] = (
    bin_summary["daily_return_std"] * np.sqrt(252)
)

print("\n" + "=" * 70)
print("EMPIRICAL STATISTICS BY HIGH-REGIME PROBABILITY")
print("=" * 70)

print(
    bin_summary[
        [
            "probability_bin",
            "observations",
            "mean_high_probability",
            "mean_absolute_return",
            "annualized_return_std",
            "mean_realized_vol_21d",
            "prob_abs_return_gt_2pct",
            "prob_loss_gt_2pct"
        ]
    ].round(4).to_string(index=False)
)

bin_summary.to_csv(
    OUTPUT / "regime_probability_bins.csv",
    index=False
)

# --------------------------------------------------
# 4. Annual relationship
# --------------------------------------------------

annual_results = []

for year, group in df.groupby("year"):

    sample = group[
        ["p_high", "realized_vol_21d"]
    ].dropna()

    if len(sample) < 3:
        continue

    annual_results.append({
        "year": year,
        "observations": len(sample),
        "mean_high_probability": sample["p_high"].mean(),
        "mean_realized_vol_21d": sample["realized_vol_21d"].mean(),
        "correlation": sample["p_high"].corr(
            sample["realized_vol_21d"]
        )
    })

annual = pd.DataFrame(annual_results)

print("\n" + "=" * 70)
print("ANNUAL REGIME PROBABILITY / VOLATILITY RELATIONSHIP")
print("=" * 70)

print(annual.round(4).to_string(index=False))

annual.to_csv(
    OUTPUT / "annual_regime_volatility_relationship.csv",
    index=False
)

# --------------------------------------------------
# 5. High-confidence classifications
# --------------------------------------------------

low_confident = df[df["p_high"] <= 0.1]
high_confident = df[df["p_high"] >= 0.9]
uncertain = df[
    (df["p_high"] > 0.4)
    & (df["p_high"] < 0.6)
]

print("\n" + "=" * 70)
print("REGIME CLASSIFICATION CONFIDENCE")
print("=" * 70)

for name, sample in [
    ("Confident Low (p <= 0.1)", low_confident),
    ("Uncertain (0.4 < p < 0.6)", uncertain),
    ("Confident High (p >= 0.9)", high_confident)
]:

    print(f"\n{name}")
    print(f"Observations: {len(sample):,}")

    print(
        "Mean absolute daily return: "
        f"{sample['abs_return'].mean():.4f}%"
    )

    print(
        "Mean trailing 21-day annualized volatility: "
        f"{sample['realized_vol_21d'].mean():.4f}%"
    )

# --------------------------------------------------
# 6. Save observation-level dataset
# --------------------------------------------------

columns = [
    "session_date",
    "log_return",
    "p_high",
    "probability_bin",
    "abs_return",
    "squared_return",
    "realized_vol_21d",
    "realized_vol_63d",
    "year"
]

df[columns].to_parquet(
    OUTPUT / "regime_probability_volatility.parquet",
    index=False
)

print("\nSaved all empirical analysis outputs.")
