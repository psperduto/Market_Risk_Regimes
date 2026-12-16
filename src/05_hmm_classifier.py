"""
05 — Two-State Gaussian Hidden Markov Model

Fit a volatility-regime HMM on historical SPY returns.
Training period: 2016–2023.
Testing period: 2024–2026.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "spy_daily_returns.parquet"
OUTPUT = ROOT / "data" / "processed" / "spy_hmm_parameters.csv"

df = pd.read_parquet(INPUT)
df["session_date"] = pd.to_datetime(df["session_date"])
df = df.sort_values("session_date").reset_index(drop=True)

train = df[df["session_date"] < "2024-01-01"].copy()
test = df[df["session_date"] >= "2024-01-01"].copy()

X_train = train[["log_return"]].to_numpy()

best_model = None
best_score = -np.inf

# Multiple initializations reduce dependence on local optima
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

# Order states by estimated return volatility
order = np.argsort(
    np.sqrt(best_model.covars_.reshape(-1))
)

means = best_model.means_.reshape(-1)[order]
vols = np.sqrt(best_model.covars_.reshape(-1))[order]

P = best_model.transmat_[np.ix_(order, order)]

print("=" * 60)
print("TWO-STATE GAUSSIAN HMM")
print("=" * 60)

print(f"\nTraining observations: {len(train):,}")
print(f"Testing observations:  {len(test):,}")
print(f"Best training log-likelihood: {best_score:.4f}")

print("\nEstimated regime parameters:")

for j in range(2):
    print(f"\nRegime {j}:")
    print(f"  Mean daily return: {means[j]:.4f}%")
    print(f"  Daily volatility:  {vols[j]:.4f}%")
    print(f"  Annualized vol.:   {vols[j] * np.sqrt(252):.2f}%")
    print(f"  Expected duration: {1 / (1 - P[j, j]):.2f} days")

print("\nTransition matrix:")
print(pd.DataFrame(P, index=["Low", "High"], columns=["Low", "High"]))

parameters = pd.DataFrame({
    "regime": ["Low", "High"],
    "mean_daily_return": means,
    "daily_volatility": vols,
    "annualized_volatility": vols * np.sqrt(252),
    "expected_duration": 1 / (1 - np.diag(P))
})

parameters.to_csv(OUTPUT, index=False)

print(f"\nSaved: {OUTPUT}")
