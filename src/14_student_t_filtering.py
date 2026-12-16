"""
14 — Student-t HMM Forward Filtering

Uses fixed parameters estimated on 2016–2023 SPY returns.

Computes:
- Predicted regime probabilities before observing each return
- Filtered regime probabilities after observing each return
- One-step-ahead predictive log density
- Hard regime classification

No future observations are used in filtering.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from scipy.special import logsumexp
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/processed/spy_daily_returns.parquet"

PARAMS = (
    ROOT / "data/processed/spy_student_t_hmm_parameters.csv"
)

TRANSITIONS = (
    ROOT / "data/processed/spy_student_t_hmm_transitions.csv"
)

OUTPUT = (
    ROOT / "data/processed/spy_student_t_hmm_filtered.parquet"
)

# --------------------------------------------------
# 1. Load returns and fitted model
# --------------------------------------------------

df = pd.read_parquet(DATA)

df["session_date"] = pd.to_datetime(df["session_date"])

df = df.sort_values("session_date").reset_index(drop=True)

params = pd.read_csv(PARAMS)
params = params.set_index("regime").loc[["Low", "High"]]

mu = params["mean_daily_return"].to_numpy(dtype=float)
scale = params["student_t_scale"].to_numpy(dtype=float)
nu = params["degrees_of_freedom"].to_numpy(dtype=float)

P_df = pd.read_csv(TRANSITIONS, index_col=0)
P = P_df.loc[["Low", "High"], ["Low", "High"]].to_numpy(
    dtype=float
)

returns = df["log_return"].to_numpy(dtype=float)

if not np.isfinite(returns).all():
    raise ValueError("Returns contain non-finite values.")

if not np.allclose(P.sum(axis=1), 1.0, atol=1e-8):
    raise ValueError("Transition matrix rows do not sum to one.")

if np.any(scale <= 0) or np.any(nu <= 2):
    raise ValueError("Invalid Student-t emission parameters.")

print("=" * 70)
print("STUDENT-T HMM FORWARD FILTERING")
print("=" * 70)

print(f"\nObservations: {len(df):,}")

print("\nRegime parameters:")
print(params.round(5).to_string())

print("\nTransition matrix:")
print(np.round(P, 6))


# --------------------------------------------------
# 2. Stationary initial distribution
# --------------------------------------------------

p01 = P[0, 1]
p10 = P[1, 0]

initial = np.array([
    p10 / (p01 + p10),
    p01 / (p01 + p10)
])

print("\nStationary initial probabilities:")
print(np.round(initial, 6))


# --------------------------------------------------
# 3. Forward filtering
# --------------------------------------------------

n = len(returns)

predicted = np.zeros((n, 2))
filtered = np.zeros((n, 2))
predictive_log_density = np.zeros(n)

log_P = np.log(P)

for t in range(n):

    # Prediction uses information through t-1.
    if t == 0:
        predicted[t] = initial
    else:
        predicted[t] = filtered[t - 1] @ P

    log_predicted = np.log(
        np.clip(predicted[t], 1e-300, 1.0)
    )

    log_emissions = np.array([
        student_t.logpdf(
            returns[t],
            df=nu[j],
            loc=mu[j],
            scale=scale[j]
        )
        for j in range(2)
    ])

    log_joint = log_predicted + log_emissions

    log_normalizer = logsumexp(log_joint)

    predictive_log_density[t] = log_normalizer

    filtered[t] = np.exp(
        log_joint - log_normalizer
    )


# --------------------------------------------------
# 4. Store results
# --------------------------------------------------

df["t_p_low_predicted"] = predicted[:, 0]
df["t_p_high_predicted"] = predicted[:, 1]

df["t_p_low_filtered"] = filtered[:, 0]
df["t_p_high_filtered"] = filtered[:, 1]

df["t_hmm_regime"] = (
    df["t_p_high_filtered"] >= 0.5
).astype(int)

df["t_log_predictive_density"] = predictive_log_density

# --------------------------------------------------
# 5. Numerical checks
# --------------------------------------------------

predicted_error = np.max(
    np.abs(predicted.sum(axis=1) - 1.0)
)

filtered_error = np.max(
    np.abs(filtered.sum(axis=1) - 1.0)
)

if predicted_error > 1e-10:
    raise ValueError("Predicted probabilities are not normalized.")

if filtered_error > 1e-10:
    raise ValueError("Filtered probabilities are not normalized.")

if not np.isfinite(predictive_log_density).all():
    raise ValueError("Non-finite predictive log densities.")

# Verify one-step prediction recursion.
recursion_error = np.max(
    np.abs(predicted[1:] - filtered[:-1] @ P)
)

if recursion_error > 1e-10:
    raise ValueError("Prediction recursion failed.")


# --------------------------------------------------
# 6. Train/test summaries
# --------------------------------------------------

train = df[df["session_date"] < "2024-01-01"]
test = df[df["session_date"] >= "2024-01-01"]

print("\n" + "=" * 70)
print("TRAIN / TEST SUMMARY")
print("=" * 70)

for label, sample in [
    ("TRAIN", train),
    ("TEST", test)
]:

    print(f"\n{label}")
    print(f"Observations: {len(sample):,}")

    print(
        "Average filtered high-regime probability: "
        f"{sample['t_p_high_filtered'].mean():.4f}"
    )

    print(
        "Hard high-regime classification frequency: "
        f"{sample['t_hmm_regime'].mean():.4f}"
    )

    print(
        "Total predictive log-likelihood: "
        f"{sample['t_log_predictive_density'].sum():.4f}"
    )

    print(
        "Average predictive log density: "
        f"{sample['t_log_predictive_density'].mean():.6f}"
    )


# --------------------------------------------------
# 7. Inspect final observations
# --------------------------------------------------

print("\n" + "=" * 70)
print("LAST TEN OBSERVATIONS")
print("=" * 70)

columns = [
    "session_date",
    "log_return",
    "t_p_high_predicted",
    "t_p_high_filtered",
    "t_hmm_regime",
    "t_log_predictive_density"
]

preview = df[columns].tail(10).copy()

numeric_columns = preview.select_dtypes(
    include="number"
).columns

preview[numeric_columns] = preview[numeric_columns].round(4)

print(preview.to_string(index=False))


# --------------------------------------------------
# 8. Save
# --------------------------------------------------

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

df.to_parquet(OUTPUT, index=False)

print("\n" + "=" * 70)
print("NUMERICAL VALIDATION")
print("=" * 70)

print(f"Predicted probability error: {predicted_error:.3e}")
print(f"Filtered probability error:  {filtered_error:.3e}")
print(f"Prediction recursion error:  {recursion_error:.3e}")

print(f"\nSaved: {OUTPUT}")
