"""
16 — Initial Regime Risk Comparison

Compare future return distributions starting from:
1. Low-volatility regime
2. High-volatility regime
3. Current filtered regime probabilities

All scenarios share the same transition and return random draws.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]

PARAMS = ROOT / "data/processed/spy_student_t_hmm_parameters.csv"
TRANSITIONS = ROOT / "data/processed/spy_student_t_hmm_transitions.csv"
FILTERED = ROOT / "data/processed/spy_student_t_hmm_filtered.parquet"

OUTPUT = ROOT / "results/initial_regime_comparison.csv"
OCCUPANCY_OUTPUT = ROOT / "results/initial_regime_occupancy.csv"

N_PATHS = 50000
MAX_HORIZON = 21
HORIZONS = [1, 5, 10, 21]
SEED = 42

rng = np.random.default_rng(SEED)

# --------------------------------------------------
# 1. Load model parameters
# --------------------------------------------------

params = pd.read_csv(PARAMS)
params = params.set_index("regime").loc[["Low", "High"]]

mu = params["mean_daily_return"].to_numpy(dtype=float)
scale = params["student_t_scale"].to_numpy(dtype=float)
nu = params["degrees_of_freedom"].to_numpy(dtype=float)

P = pd.read_csv(TRANSITIONS, index_col=0)
P = P.loc[["Low", "High"], ["Low", "High"]].to_numpy(dtype=float)

df = pd.read_parquet(FILTERED)
df["session_date"] = pd.to_datetime(df["session_date"])
df = df.sort_values("session_date")

latest = df.iloc[-1]

current_prob = np.array([
    latest["t_p_low_filtered"],
    latest["t_p_high_filtered"]
], dtype=float)

if not np.allclose(P.sum(axis=1), 1.0, atol=1e-10):
    raise ValueError("Invalid transition matrix.")

if not np.isclose(current_prob.sum(), 1.0, atol=1e-10):
    raise ValueError("Invalid current regime probabilities.")

scenarios = {
    "Low start": np.array([1.0, 0.0]),
    "High start": np.array([0.0, 1.0]),
    "Current estimate": current_prob
}

print("=" * 70)
print("INITIAL REGIME COMPARISON")
print("=" * 70)

print(f"\nCurrent observation: {latest['session_date'].date()}")
print(f"Paths per scenario: {N_PATHS:,}")
print(f"Maximum horizon: {MAX_HORIZON} days")

# --------------------------------------------------
# 2. Generate common random numbers
# --------------------------------------------------

initial_uniform = rng.random(N_PATHS)

transition_uniform = rng.random(
    (N_PATHS, MAX_HORIZON)
)

# One uniform return draw per path/day, transformed
# through the appropriate regime-specific inverse CDF.
return_uniform = rng.random(
    (N_PATHS, MAX_HORIZON)
)

return_uniform = np.clip(
    return_uniform, 1e-12, 1 - 1e-12
)

# --------------------------------------------------
# 3. Risk summary function
# --------------------------------------------------

def summarize(values, scenario, horizon):

    q05, q01 = np.quantile(values, [0.05, 0.01])

    return {
        "scenario": scenario,
        "horizon": horizon,
        "mean_return": values.mean(),
        "return_std": values.std(ddof=1),
        "var95": -q05,
        "var99": -q01,
        "es95": -values[values <= q05].mean(),
        "es99": -values[values <= q01].mean(),
        "prob_loss_2pct": np.mean(values < -2),
        "prob_loss_5pct": np.mean(values < -5),
        "prob_loss_10pct": np.mean(values < -10)
    }

# --------------------------------------------------
# 4. Simulate scenarios
# --------------------------------------------------

results = []
occupancy = []

for scenario, initial_prob in scenarios.items():

    print(f"\nSimulating: {scenario}")

    # State 0 = Low, state 1 = High.
    current_states = (
        initial_uniform < initial_prob[1]
    ).astype(np.int8)

    cumulative_log_return = np.zeros(N_PATHS)

    for h in range(MAX_HORIZON):

        # Transition into the next trading day's regime.
        next_states = (
            transition_uniform[:, h]
            < P[current_states, 1]
        ).astype(np.int8)

        # Generate regime-specific Student-t returns.
        daily_returns = np.empty(N_PATHS)

        for j in (0, 1):

            mask = next_states == j

            if mask.any():

                daily_returns[mask] = student_t.ppf(
                    return_uniform[mask, h],
                    df=nu[j],
                    loc=mu[j],
                    scale=scale[j]
                )

        cumulative_log_return += daily_returns

        horizon = h + 1

        # Analytic high-state probability after h transitions.
        analytic_prob = (
            initial_prob @ np.linalg.matrix_power(P, horizon)
        )[1]

        occupancy.append({
            "scenario": scenario,
            "horizon": horizon,
            "simulated_p_high": next_states.mean(),
            "analytic_p_high": analytic_prob
        })

        if horizon in HORIZONS:

            cumulative_simple_return = (
                100 * np.expm1(cumulative_log_return / 100)
            )

            results.append(
                summarize(
                    cumulative_simple_return,
                    scenario,
                    horizon
                )
            )

        current_states = next_states

# --------------------------------------------------
# 5. Save results
# --------------------------------------------------

summary = pd.DataFrame(results)
occupancy_df = pd.DataFrame(occupancy)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

summary.to_csv(OUTPUT, index=False)
occupancy_df.to_csv(OCCUPANCY_OUTPUT, index=False)

# --------------------------------------------------
# 6. Report comparisons
# --------------------------------------------------

print("\n" + "=" * 70)
print("99% VALUE AT RISK BY INITIAL REGIME")
print("=" * 70)

print(
    summary.pivot(
        index="horizon",
        columns="scenario",
        values="var99"
    ).round(4).to_string()
)

print("\n" + "=" * 70)
print("99% EXPECTED SHORTFALL BY INITIAL REGIME")
print("=" * 70)

print(
    summary.pivot(
        index="horizon",
        columns="scenario",
        values="es99"
    ).round(4).to_string()
)

print("\n" + "=" * 70)
print("PROBABILITY OF LOSING MORE THAN 5%")
print("=" * 70)

loss5 = summary.pivot(
    index="horizon",
    columns="scenario",
    values="prob_loss_5pct"
) * 100

print(loss5.round(3).to_string())

print("\n" + "=" * 70)
print("HIGH-REGIME OCCUPANCY VALIDATION")
print("=" * 70)

print(
    occupancy_df[
        occupancy_df["horizon"].isin(HORIZONS)
    ].round(5).to_string(index=False)
)

max_error = (
    occupancy_df["simulated_p_high"]
    - occupancy_df["analytic_p_high"]
).abs().max()

print(
    f"\nMaximum simulated vs analytic "
    f"occupancy error: {max_error:.6f}"
)

print("\nSaved:")
print(OUTPUT)
print(OCCUPANCY_OUTPUT)
