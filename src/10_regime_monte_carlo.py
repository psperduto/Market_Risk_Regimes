"""
10 — Regime-Conditioned Monte Carlo

One-day-ahead SPY return distribution forecasts.

HMM:
    Two-state Gaussian mixture using predicted
    regime probabilities and training parameters.

Benchmark:
    Single Gaussian estimated from training returns.

Evaluation:
    2024–2026, using only information available
    before each forecasted return.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "spy_hmm_filtered.parquet"
PARAMETERS = ROOT / "data" / "processed" / "spy_hmm_parameters.csv"

OUTPUT = ROOT / "results" / "monte_carlo_forecasts.csv"

N_SIMULATIONS = 20000
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

df = pd.read_parquet(DATA)
df["session_date"] = pd.to_datetime(df["session_date"])
df = df.sort_values("session_date").reset_index(drop=True)

params = pd.read_csv(PARAMETERS)

print("=" * 70)
print("REGIME-CONDITIONED MONTE CARLO FORECASTING")
print("=" * 70)

print("\nHMM parameter file:")
print(params.to_string(index=False))

# --------------------------------------------------
# 1. Extract fitted regime parameters
# --------------------------------------------------

required = {
    "regime",
    "mean_daily_return",
    "daily_volatility"
}

if not required.issubset(params.columns):
    raise ValueError(
        f"Unexpected parameter columns: {list(params.columns)}"
    )

# Match the regime ordering used in the HMM filtering.
params = params.set_index("regime").loc[["Low", "High"]]

means = params["mean_daily_return"].to_numpy(dtype=float)
stds = params["daily_volatility"].to_numpy(dtype=float)

if not np.all(np.isfinite(means)):
    raise ValueError("Invalid regime means.")

if not np.all(np.isfinite(stds)) or np.any(stds <= 0):
    raise ValueError("Invalid regime standard deviations.")

print("\nRegime parameters:")
for j in range(2):
    print(
        f"Regime {j}: mean={means[j]:.6f}%, "
        f"std={stds[j]:.6f}%"
    )

# --------------------------------------------------
# 2. Fit single-Gaussian training benchmark
# --------------------------------------------------

train = df.loc[
    df["session_date"] < "2024-01-01"
].copy()

benchmark_mean = train["log_return"].mean()
benchmark_std = train["log_return"].std(ddof=0)

print("\nSingle-Gaussian benchmark:")
print(f"Mean: {benchmark_mean:.6f}%")
print(f"Std:  {benchmark_std:.6f}%")

# --------------------------------------------------
# 3. One-day-ahead test forecasts
# --------------------------------------------------

test = df.loc[
    df["session_date"] >= "2024-01-01"
].copy()

results = []

for row in test.itertuples(index=False):

    p_high = float(row.p_high_predicted)

    if not 0 <= p_high <= 1:
        raise ValueError("Invalid predicted regime probability.")

    # Simulate tomorrow's latent regime.
    simulated_states = rng.choice(
        [0, 1],
        size=N_SIMULATIONS,
        p=[1 - p_high, p_high]
    )

    # Draw returns from the selected regime.
    simulated_returns = rng.normal(
        loc=means[simulated_states],
        scale=stds[simulated_states]
    )

    # HMM predictive risk statistics.
    hmm_mean = simulated_returns.mean()
    hmm_std = simulated_returns.std(ddof=0)

    hmm_var95 = -np.quantile(simulated_returns, 0.05)
    hmm_var99 = -np.quantile(simulated_returns, 0.01)

    hmm_es95 = -simulated_returns[
        simulated_returns <= -hmm_var95
    ].mean()

    hmm_es99 = -simulated_returns[
        simulated_returns <= -hmm_var99
    ].mean()

    hmm_prob_loss2 = np.mean(simulated_returns < -2.0)

    # Analytic single-Gaussian benchmark.
    baseline_var95 = -norm.ppf(
        0.05, benchmark_mean, benchmark_std
    )

    baseline_var99 = -norm.ppf(
        0.01, benchmark_mean, benchmark_std
    )

    z95 = norm.ppf(0.05)
    z99 = norm.ppf(0.01)

    baseline_es95 = (
        -benchmark_mean
        + benchmark_std * norm.pdf(z95) / 0.05
    )

    baseline_es99 = (
        -benchmark_mean
        + benchmark_std * norm.pdf(z99) / 0.01
    )

    baseline_prob_loss2 = norm.cdf(
        -2.0, benchmark_mean, benchmark_std
    )

    results.append({
        "session_date": row.session_date,
        "realized_return": row.log_return,
        "p_high_predicted": p_high,

        "hmm_mean": hmm_mean,
        "hmm_std": hmm_std,
        "hmm_var95": hmm_var95,
        "hmm_var99": hmm_var99,
        "hmm_es95": hmm_es95,
        "hmm_es99": hmm_es99,
        "hmm_prob_loss2": hmm_prob_loss2,

        "baseline_mean": benchmark_mean,
        "baseline_std": benchmark_std,
        "baseline_var95": baseline_var95,
        "baseline_var99": baseline_var99,
        "baseline_es95": baseline_es95,
        "baseline_es99": baseline_es99,
        "baseline_prob_loss2": baseline_prob_loss2
    })

forecasts = pd.DataFrame(results)

# --------------------------------------------------
# 4. Validation
# --------------------------------------------------

assert len(forecasts) == len(test)

assert forecasts[
    ["hmm_var95", "hmm_var99", "hmm_es95", "hmm_es99"]
].notna().all().all()

assert (
    forecasts["hmm_es99"] >= forecasts["hmm_var99"]
).all()

assert (
    forecasts["hmm_es95"] >= forecasts["hmm_var95"]
).all()

# --------------------------------------------------
# 5. Summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("FORECAST SUMMARY")
print("=" * 70)

print(f"\nForecast observations: {len(forecasts):,}")

summary_columns = [
    "hmm_std",
    "hmm_var95",
    "hmm_var99",
    "hmm_es95",
    "hmm_es99",
    "hmm_prob_loss2"
]

print(
    forecasts[summary_columns]
    .describe()
    .round(4)
    .to_string()
)

print("\nSINGLE-GAUSSIAN BENCHMARK")

print(f"95% VaR: {baseline_var95:.4f}%")
print(f"99% VaR: {baseline_var99:.4f}%")
print(f"95% ES:  {baseline_es95:.4f}%")
print(f"99% ES:  {baseline_es99:.4f}%")

print("\nFIRST FIVE FORECASTS")

print(
    forecasts[
        [
            "session_date",
            "realized_return",
            "p_high_predicted",
            "hmm_var95",
            "hmm_var99",
            "baseline_var99"
        ]
    ].head().round(4).to_string(index=False)
)

# --------------------------------------------------
# 6. Save forecasts
# --------------------------------------------------

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

forecasts.to_csv(OUTPUT, index=False)

print(f"\nSaved: {OUTPUT}")
