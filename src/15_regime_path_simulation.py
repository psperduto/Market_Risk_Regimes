"""
15 — Regime-Conditioned Monte Carlo Path Simulation

Simulate future SPY returns using:
- Current filtered Student-t HMM regime probabilities
- Fitted Markov transition matrix
- Regime-specific Student-t return distributions

Horizons: 1, 5, 10, 21 trading days.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FILTERED = ROOT / "data/processed/spy_student_t_hmm_filtered.parquet"
PARAMS = ROOT / "data/processed/spy_student_t_hmm_parameters.csv"
TRANSITIONS = ROOT / "data/processed/spy_student_t_hmm_transitions.csv"

OUTPUT_SUMMARY = ROOT / "results/regime_path_risk_summary.csv"
OUTPUT_PATHS = ROOT / "results/regime_simulated_paths.parquet"

N_PATHS = 20000
MAX_HORIZON = 21
HORIZONS = [1, 5, 10, 21]
SEED = 42

rng = np.random.default_rng(SEED)

# --------------------------------------------------
# 1. Load fitted model and current regime
# --------------------------------------------------

df = pd.read_parquet(FILTERED)
df["session_date"] = pd.to_datetime(df["session_date"])
df = df.sort_values("session_date")

params = pd.read_csv(PARAMS)
params = params.set_index("regime").loc[["Low", "High"]]

mu = params["mean_daily_return"].to_numpy(dtype=float)
scale = params["student_t_scale"].to_numpy(dtype=float)
nu = params["degrees_of_freedom"].to_numpy(dtype=float)

P = pd.read_csv(TRANSITIONS, index_col=0)
P = P.loc[["Low", "High"], ["Low", "High"]].to_numpy(dtype=float)

latest = df.iloc[-1]

initial_probabilities = np.array([
    latest["t_p_low_filtered"],
    latest["t_p_high_filtered"]
], dtype=float)

if not np.isclose(initial_probabilities.sum(), 1.0):
    raise ValueError("Initial probabilities do not sum to one.")

if not np.allclose(P.sum(axis=1), 1.0):
    raise ValueError("Transition matrix rows do not sum to one.")

print("=" * 70)
print("REGIME-CONDITIONED MONTE CARLO SIMULATION")
print("=" * 70)

print(f"\nLast observed date: {latest['session_date'].date()}")
print(f"Simulated paths: {N_PATHS:,}")
print(f"Maximum horizon: {MAX_HORIZON} trading days")

print("\nCurrent filtered regime probabilities:")
print(f"Low:  {initial_probabilities[0]:.6f}")
print(f"High: {initial_probabilities[1]:.6f}")

print("\nTransition matrix:")
print(np.round(P, 6))


# --------------------------------------------------
# 2. Simulate latent states and daily returns
# --------------------------------------------------

states = np.zeros((N_PATHS, MAX_HORIZON), dtype=np.int8)
returns = np.zeros((N_PATHS, MAX_HORIZON), dtype=float)

# Draw current state S_t from filtered probabilities.
current_states = rng.choice(
    2,
    size=N_PATHS,
    p=initial_probabilities
)

for h in range(MAX_HORIZON):

    # Advance one trading day using the transition matrix.
    transition_draw = rng.random(N_PATHS)

    probability_high = P[current_states, 1]

    next_states = (
        transition_draw < probability_high
    ).astype(np.int8)

    states[:, h] = next_states

    # Draw returns conditional on the simulated regime.
    for regime in [0, 1]:

        mask = next_states == regime
        count = int(mask.sum())

        if count > 0:

            returns[mask, h] = (
                mu[regime]
                + scale[regime]
                * rng.standard_t(
                    df=nu[regime],
                    size=count
                )
            )

    current_states = next_states


# --------------------------------------------------
# 3. Convert daily log returns to cumulative returns
# --------------------------------------------------

cumulative_log_returns = np.cumsum(returns, axis=1)

cumulative_simple_returns = (
    100 * np.expm1(cumulative_log_returns / 100)
)


# --------------------------------------------------
# 4. Calculate risk statistics
# --------------------------------------------------

def risk_statistics(values, horizon):

    values = np.asarray(values)

    q05 = np.quantile(values, 0.05)
    q01 = np.quantile(values, 0.01)

    es95 = -values[values <= q05].mean()
    es99 = -values[values <= q01].mean()

    return {
        "horizon": horizon,
        "mean_return": values.mean(),
        "median_return": np.median(values),
        "return_std": values.std(ddof=1),
        "var95": -q05,
        "var99": -q01,
        "es95": es95,
        "es99": es99,
        "prob_loss_2pct": np.mean(values < -2),
        "prob_loss_5pct": np.mean(values < -5),
        "prob_loss_10pct": np.mean(values < -10),
        "prob_positive": np.mean(values > 0)
    }


summary = []

for horizon in HORIZONS:

    cumulative = cumulative_simple_returns[:, horizon - 1]

    summary.append(
        risk_statistics(cumulative, horizon)
    )

summary = pd.DataFrame(summary)


# --------------------------------------------------
# 5. Save simulation paths
# --------------------------------------------------

path_data = {
    "path_id": np.arange(N_PATHS)
}

for h in range(MAX_HORIZON):

    path_data[f"state_day_{h+1}"] = states[:, h]
    path_data[f"return_day_{h+1}"] = returns[:, h]
    path_data[f"cumulative_day_{h+1}"] = (
        cumulative_simple_returns[:, h]
    )

paths_df = pd.DataFrame(path_data)

OUTPUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

summary.to_csv(OUTPUT_SUMMARY, index=False)
paths_df.to_parquet(OUTPUT_PATHS, index=False)


# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

print("\n" + "=" * 70)
print("SIMULATED RISK BY FORECAST HORIZON")
print("=" * 70)

print(
    summary[
        [
            "horizon",
            "mean_return",
            "return_std",
            "var95",
            "var99",
            "es95",
            "es99"
        ]
    ].round(4).to_string(index=False)
)

print("\n" + "=" * 70)
print("PROBABILITY OF CUMULATIVE LOSSES")
print("=" * 70)

probabilities = summary[
    [
        "horizon",
        "prob_loss_2pct",
        "prob_loss_5pct",
        "prob_loss_10pct",
        "prob_positive"
    ]
].copy()

for col in probabilities.columns:

    if col != "horizon":
        probabilities[col] *= 100

print(probabilities.round(3).to_string(index=False))

print("\n" + "=" * 70)
print("SIMULATED REGIME OCCUPANCY")
print("=" * 70)

for horizon in HORIZONS:

    high_fraction = states[:, horizon - 1].mean()

    print(
        f"Day {horizon:2d}: "
        f"P(High regime) = {high_fraction:.4f}"
    )

print("\nSaved:")
print(OUTPUT_SUMMARY)
print(OUTPUT_PATHS)
