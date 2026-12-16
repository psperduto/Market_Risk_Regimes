"""
17 — Historical Empirical Characterization

Analyze filtered Student-t HMM regimes:
- Regime occupancy
- Empirical return distributions
- Annual high-regime frequency
- Historical high-volatility episodes

Regime classification uses filtered probabilities.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/spy_student_t_hmm_filtered.parquet"
OUTPUT = ROOT / "results"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(INPUT)

df["session_date"] = pd.to_datetime(df["session_date"])
df = df.sort_values("session_date").reset_index(drop=True)

df["regime"] = np.where(
    df["t_p_high_filtered"] >= 0.5,
    "High",
    "Low"
)

df["year"] = df["session_date"].dt.year

print("=" * 70)
print("HISTORICAL STUDENT-T HMM REGIME ANALYSIS")
print("=" * 70)

print(f"\nObservations: {len(df):,}")
print(
    f"Period: {df['session_date'].min().date()} "
    f"to {df['session_date'].max().date()}"
)

# --------------------------------------------------
# 1. Empirical regime statistics
# --------------------------------------------------

def summarize_regime(group):

    r = group["log_return"].to_numpy()

    q01 = np.quantile(r, 0.01)
    q05 = np.quantile(r, 0.05)

    return pd.Series({
        "observations": len(r),
        "mean_return": np.mean(r),
        "daily_volatility": np.std(r, ddof=1),
        "annualized_volatility": np.std(r, ddof=1) * np.sqrt(252),
        "median_return": np.median(r),
        "skewness": pd.Series(r).skew(),
        "excess_kurtosis": pd.Series(r).kurt(),
        "empirical_var95": -q05,
        "empirical_var99": -q01,
        "empirical_es95": -r[r <= q05].mean(),
        "empirical_es99": -r[r <= q01].mean(),
        "prob_abs_return_gt_2pct": np.mean(np.abs(r) > 2),
        "prob_loss_gt_2pct": np.mean(r < -2)
    })


regime_stats = pd.DataFrame({
    name: summarize_regime(group)
    for name, group in df.groupby("regime")
}).T

regime_stats.index.name = "regime"

print("\n" + "=" * 70)
print("EMPIRICAL RETURN DISTRIBUTIONS")
print("=" * 70)

print(regime_stats.round(4).to_string())

regime_stats.to_csv(
    OUTPUT / "historical_regime_statistics.csv"
)

# --------------------------------------------------
# 2. Regime occupancy
# --------------------------------------------------

print("\n" + "=" * 70)
print("REGIME OCCUPANCY")
print("=" * 70)

counts = df["regime"].value_counts()

for regime in ["Low", "High"]:

    n = counts.get(regime, 0)

    print(
        f"{regime}: {n:,} observations "
        f"({100 * n / len(df):.2f}%)"
    )

print(
    "Average filtered high probability: "
    f"{df['t_p_high_filtered'].mean():.4f}"
)

# --------------------------------------------------
# 3. Annual regime frequency
# --------------------------------------------------

annual = df.groupby("year").agg(
    trading_days=("regime", "size"),
    high_days=("t_hmm_regime", "sum"),
    average_high_probability=("t_p_high_filtered", "mean"),
    annual_return_volatility=("log_return", "std")
)

annual["high_fraction"] = (
    annual["high_days"] / annual["trading_days"]
)

annual["annualized_return_volatility"] = (
    annual["annual_return_volatility"] * np.sqrt(252)
)

annual.to_csv(
    OUTPUT / "annual_regime_occupancy.csv"
)

print("\n" + "=" * 70)
print("ANNUAL HIGH-VOLATILITY REGIME OCCUPANCY")
print("=" * 70)

print(
    annual[
        [
            "trading_days",
            "high_days",
            "high_fraction",
            "average_high_probability",
            "annualized_return_volatility"
        ]
    ].round(4).to_string()
)

# --------------------------------------------------
# 4. Historical high-volatility episodes
# --------------------------------------------------

high = (df["regime"] == "High").astype(int)

# Each change in hard regime classification starts
# a new contiguous episode.
df["episode_id"] = high.ne(high.shift()).cumsum()

episodes = []

for _, group in df.groupby("episode_id"):

    if group["regime"].iloc[0] != "High":
        continue

    r = group["log_return"].to_numpy()

    episodes.append({
        "start_date": group["session_date"].iloc[0],
        "end_date": group["session_date"].iloc[-1],
        "trading_days": len(group),
        "mean_high_probability": (
            group["t_p_high_filtered"].mean()
        ),
        "mean_return": r.mean(),
        "daily_volatility": (
            r.std(ddof=1) if len(r) > 1 else np.nan
        ),
        "worst_daily_return": r.min(),
        "best_daily_return": r.max(),
        "cumulative_return": (
            100 * np.expm1(r.sum() / 100)
        )
    })

episodes = pd.DataFrame(episodes)

if not episodes.empty:

    episodes = episodes.sort_values(
        ["trading_days", "start_date"],
        ascending=[False, True]
    ).reset_index(drop=True)

    episodes.to_csv(
        OUTPUT / "historical_high_regime_episodes.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("LONGEST HIGH-VOLATILITY EPISODES")
    print("=" * 70)

    print(
        episodes.head(15).round(4).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("EPISODE DURATION STATISTICS")
    print("=" * 70)

    print(
        episodes["trading_days"].describe().round(3).to_string()
    )

    print(
        f"\nTotal high-regime episodes: {len(episodes)}"
    )

# --------------------------------------------------
# 5. Recent historical period
# --------------------------------------------------

recent = df[
    df["session_date"] >= "2026-10-01"
].copy()

print("\n" + "=" * 70)
print("OCTOBER–NOVEMBER 2026 REGIME HISTORY")
print("=" * 70)

print(
    recent[
        [
            "session_date",
            "log_return",
            "t_p_high_filtered",
            "regime"
        ]
    ].round(4).to_string(index=False)
)

print("\nSaved empirical analysis files to:")
print(OUTPUT)
