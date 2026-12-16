"""
06 — HMM Forward Filtering

Compute filtered regime probabilities using only
information available through each observation.

Training: 2016–2023
Testing:  2024–2026
"""

from pathlib import Path
import numpy as np
import pandas as pd

from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "spy_daily_returns.parquet"
BASELINE = ROOT / "data" / "processed" / "spy_volatility_regimes.parquet"
OUTPUT = ROOT / "data" / "processed" / "spy_hmm_filtered.parquet"

df = pd.read_parquet(INPUT)
df["session_date"] = pd.to_datetime(df["session_date"])
df = df.sort_values("session_date").reset_index(drop=True)

train_mask = df["session_date"] < "2024-01-01"
test_mask = ~train_mask

X_train = df.loc[train_mask, ["log_return"]].to_numpy()

# --------------------------------------------------
# 1. Fit the same two-state Gaussian HMM
# --------------------------------------------------

best_model = None
best_score = -np.inf

for seed in range(20):

    model = GaussianHMM(
        n_components=2,
        covariance_type="diag",
        n_iter=1000,
        tol=1e-6,
        random_state=seed,
        min_covar=1e-4
    )

    model.fit(X_train)

    score = model.score(X_train)

    if model.monitor_.converged and score > best_score:
        best_score = score
        best_model = model

if best_model is None:
    raise RuntimeError("No converged HMM found.")

# --------------------------------------------------
# 2. Extract and order parameters by volatility
# --------------------------------------------------

order = np.argsort(
    np.sqrt(best_model.covars_.reshape(-1))
)

mu = best_model.means_.reshape(-1)[order]
sigma = np.sqrt(best_model.covars_.reshape(-1))[order]

P = best_model.transmat_[np.ix_(order, order)]
initial = best_model.startprob_[order]

# --------------------------------------------------
# 3. Forward filtering in log probability space
# --------------------------------------------------

returns = df["log_return"].to_numpy()

filtered = np.zeros((len(returns), 2))
predicted = np.zeros((len(returns), 2))
log_predictive_density = np.zeros(len(returns))

log_P = np.log(np.maximum(P, 1e-300))
log_initial = np.log(np.maximum(initial, 1e-300))

for t, r in enumerate(returns):

    # Prediction before observing return at time t
    if t == 0:
        log_prior = log_initial.copy()
    else:
        log_prior = logsumexp(
            np.log(np.maximum(filtered[t - 1], 1e-300))[:, None]
            + log_P,
            axis=0
        )

    log_prior -= logsumexp(log_prior)

    predicted[t] = np.exp(log_prior)

    # Gaussian observation likelihood for each state
    log_emission = norm.logpdf(r, loc=mu, scale=sigma)

    # Update using observed return
    log_joint = log_prior + log_emission

    log_density = logsumexp(log_joint)
    log_posterior = log_joint - log_density

    filtered[t] = np.exp(log_posterior)
    log_predictive_density[t] = log_density

# --------------------------------------------------
# 4. Store regime probabilities
# --------------------------------------------------

df["p_low_filtered"] = filtered[:, 0]
df["p_high_filtered"] = filtered[:, 1]

df["p_high_predicted"] = predicted[:, 1]

df["hmm_regime"] = (
    df["p_high_filtered"] >= 0.5
).astype(int)

df["log_predictive_density"] = log_predictive_density

# --------------------------------------------------
# 5. Compare with volatility-threshold baseline
# --------------------------------------------------

baseline = pd.read_parquet(BASELINE)

baseline["session_date"] = pd.to_datetime(
    baseline["session_date"]
)

df = df.merge(
    baseline[["session_date", "regime"]],
    on="session_date",
    how="left"
)

df = df.rename(columns={"regime": "threshold_regime"})

# --------------------------------------------------
# 6. Diagnostics
# --------------------------------------------------

print("=" * 60)
print("TWO-STATE HMM — FORWARD FILTERING")
print("=" * 60)

print(f"\nTraining log-likelihood: {best_score:.4f}")

print("\nOrdered regime parameters:")

for j in range(2):
    print(
        f"Regime {j}: mean={mu[j]:.4f}%, "
        f"daily volatility={sigma[j]:.4f}%"
    )

print("\nTransition matrix:")
print(pd.DataFrame(P).round(6).to_string(index=False))

for label, mask in [
    ("TRAINING", train_mask),
    ("TESTING", test_mask)
]:

    subset = df.loc[mask]

    print(f"\n{label} FILTERING RESULTS")
    print(f"Observations: {len(subset):,}")

    print(
        "Average high-regime probability: "
        f"{subset['p_high_filtered'].mean():.4f}"
    )

    print(
        "Days classified high-volatility: "
        f"{100 * subset['hmm_regime'].mean():.2f}%"
    )

    valid = subset["threshold_regime"].notna()

    if valid.any():

        agreement = (
            subset.loc[valid, "hmm_regime"]
            ==
            subset.loc[valid, "threshold_regime"].astype(int)
        ).mean()

        print(
            "Agreement with threshold classifier: "
            f"{100 * agreement:.2f}%"
        )

print("\nFinal ten observations:")
print(
    df[
        [
            "session_date",
            "log_return",
            "p_high_filtered",
            "hmm_regime",
            "threshold_regime"
        ]
    ].tail(10).round(4).to_string(index=False)
)

print("\nNumerical validation:")

probability_sums = filtered.sum(axis=1)

print(
    "Maximum probability-sum error: "
    f"{np.max(np.abs(probability_sums - 1)):.3e}"
)

print(
    "Forward log-likelihood (training): "
    f"{log_predictive_density[train_mask].sum():.4f}"
)

print(
    "Forward log-likelihood (testing): "
    f"{log_predictive_density[test_mask].sum():.4f}"
)

df.to_parquet(OUTPUT, index=False)

print(f"\nSaved: {OUTPUT}")
