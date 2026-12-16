"""
13 — Two-State Student-t HMM (Numba accelerated)

Fits regime-specific Student-t emissions using maximum likelihood.
Uses the 2016–2023 training sample only.
"""

from pathlib import Path
from time import perf_counter
from math import exp, log, log1p, lgamma, pi

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/spy_daily_returns.parquet"
GAUSSIAN_PARAMS = ROOT / "data/processed/spy_hmm_parameters.csv"

OUTPUT_PARAMS = ROOT / "data/processed/spy_student_t_hmm_parameters.csv"
OUTPUT_TRANSITIONS = ROOT / "data/processed/spy_student_t_hmm_transitions.csv"
OUTPUT_FIT = ROOT / "results/student_t_hmm_fit.csv"

N_STARTS = 8
rng = np.random.default_rng(42)

df = pd.read_parquet(DATA)
df["session_date"] = pd.to_datetime(df["session_date"])

train = df.loc[df["session_date"] < "2024-01-01"].sort_values("session_date")
returns = np.ascontiguousarray(
    train["log_return"].to_numpy(dtype=np.float64)
)

if not np.isfinite(returns).all():
    raise ValueError("Invalid training returns.")

print("=" * 70, flush=True)
print("NUMBA-ACCELERATED TWO-STATE STUDENT-T HMM", flush=True)
print("=" * 70, flush=True)
print(f"Training observations: {len(returns):,}", flush=True)
print(
    f"Period: {train['session_date'].min().date()} "
    f"to {train['session_date'].max().date()}",
    flush=True
)


# --------------------------------------------------
# 1. Compiled numerical functions
# --------------------------------------------------

@njit
def logaddexp2(a, b):
    m = max(a, b)
    return m + log(exp(a - m) + exp(b - m))


@njit
def t_logpdf(x, mu, scale, nu):
    z = (x - mu) / scale

    return (
        lgamma((nu + 1.0) / 2.0)
        - lgamma(nu / 2.0)
        - 0.5 * log(nu * pi)
        - log(scale)
        - ((nu + 1.0) / 2.0) * log1p(z * z / nu)
    )


@njit
def compiled_forward(theta, observations):

    mu0, mu1 = theta[0], theta[1]

    scale0 = exp(theta[2])
    scale1 = exp(theta[3])

    nu0 = 2.0 + exp(theta[4])
    nu1 = 2.0 + exp(theta[5])

    stay0 = 1.0 / (1.0 + exp(-theta[6]))
    stay1 = 1.0 / (1.0 + exp(-theta[7]))

    p01 = 1.0 - stay0
    p10 = 1.0 - stay1

    stationary0 = p10 / (p01 + p10)
    stationary1 = p01 / (p01 + p10)

    log00 = log(stay0)
    log01 = log(p01)
    log10 = log(p10)
    log11 = log(stay1)

    a0 = log(stationary0) + t_logpdf(
        observations[0], mu0, scale0, nu0
    )

    a1 = log(stationary1) + t_logpdf(
        observations[0], mu1, scale1, nu1
    )

    for k in range(1, len(observations)):

        x = observations[k]

        new0 = (
            logaddexp2(a0 + log00, a1 + log10)
            + t_logpdf(x, mu0, scale0, nu0)
        )

        new1 = (
            logaddexp2(a0 + log01, a1 + log11)
            + t_logpdf(x, mu1, scale1, nu1)
        )

        a0, a1 = new0, new1

    return logaddexp2(a0, a1)


def unpack(theta):

    mu = theta[:2]
    scale = np.exp(theta[2:4])
    nu = 2.0 + np.exp(theta[4:6])

    stay = 1.0 / (1.0 + np.exp(-theta[6:8]))

    P = np.array([
        [stay[0], 1.0 - stay[0]],
        [1.0 - stay[1], stay[1]]
    ])

    return mu, scale, nu, P


def objective(theta):
    value = compiled_forward(theta, returns)
    return -value if np.isfinite(value) else 1e12


def pack(mu, scale, nu, stay):

    return np.concatenate([
        mu,
        np.log(scale),
        np.log(nu - 2.0),
        np.log(stay / (1.0 - stay))
    ])


# --------------------------------------------------
# 2. Compile before optimization
# --------------------------------------------------

sample_mean = returns.mean()
sample_std = returns.std(ddof=0)

bounds = (
    [(-2.0, 2.0)] * 2
    + [(np.log(0.1), np.log(5.0))] * 2
    + [(np.log(0.05), np.log(198.0))] * 2
    + [(-1.0, 7.0)] * 2
)

print("\nCompiling forward algorithm...", flush=True)

compile_start = perf_counter()

warmup = pack(
    np.array([0.1, -0.1]),
    np.array([0.6, 1.5]),
    np.array([10.0, 5.0]),
    np.array([0.98, 0.96])
)

compiled_forward(warmup, returns)

print(
    f"Compilation completed in "
    f"{perf_counter() - compile_start:.2f} seconds.",
    flush=True
)


# --------------------------------------------------
# 3. Optimization starting points
# --------------------------------------------------

starts = []

if GAUSSIAN_PARAMS.exists():

    gp = pd.read_csv(GAUSSIAN_PARAMS)
    gp = gp.set_index("regime").loc[["Low", "High"]]

    g_mu = gp["mean_daily_return"].to_numpy(dtype=float)
    g_std = gp["daily_volatility"].to_numpy(dtype=float)

    initial_nu = np.array([15.0, 6.0])

    # Match initial Student-t standard deviations
    # approximately to the Gaussian HMM estimates.
    initial_scale = g_std * np.sqrt(
        (initial_nu - 2.0) / initial_nu
    )

    starts.append(
        pack(
            g_mu,
            initial_scale,
            initial_nu,
            np.array([0.98, 0.965])
        )
    )

    print("Gaussian HMM initialization loaded.", flush=True)

while len(starts) < N_STARTS:

    mu = np.array([
        sample_mean + rng.normal(0.05, 0.05),
        sample_mean + rng.normal(-0.05, 0.10)
    ])

    scale = np.array([
        sample_std * rng.uniform(0.35, 0.65),
        sample_std * rng.uniform(1.0, 1.8)
    ])

    nu = np.array([
        rng.uniform(4.0, 20.0),
        rng.uniform(2.5, 10.0)
    ])

    stay = np.array([
        rng.uniform(0.95, 0.995),
        rng.uniform(0.90, 0.99)
    ])

    starts.append(pack(mu, scale, nu, stay))


# --------------------------------------------------
# 4. Fit model
# --------------------------------------------------

best = None
total_start = perf_counter()

print("\nStarting maximum likelihood estimation...\n", flush=True)

for i, theta0 in enumerate(starts, start=1):

    start_time = perf_counter()

    result = minimize(
        objective,
        theta0,
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": 400,
            "ftol": 1e-9
        }
    )

    elapsed = perf_counter() - start_time

    print(
        f"Start {i:02d}/{N_STARTS}: "
        f"LL={-result.fun:.4f}, "
        f"success={result.success}, "
        f"iterations={result.nit}, "
        f"time={elapsed:.2f}s",
        flush=True
    )

    if (
        result.success
        and np.isfinite(result.fun)
        and (best is None or result.fun < best.fun)
    ):
        best = result

if best is None:
    raise RuntimeError(
        "No optimization start converged successfully. "
        "Inspect the printed optimization results."
    )


# --------------------------------------------------
# 5. Sort and report fitted regimes
# --------------------------------------------------

mu, scale, nu, P = unpack(best.x)

std = scale * np.sqrt(nu / (nu - 2.0))

order = np.argsort(std)

mu = mu[order]
scale = scale[order]
nu = nu[order]
std = std[order]
P = P[np.ix_(order, order)]

duration = 1.0 / (1.0 - np.diag(P))

ll = -best.fun
n = len(returns)
k = 8

aic = 2 * k - 2 * ll
bic = np.log(n) * k - 2 * ll

params = pd.DataFrame({
    "regime": ["Low", "High"],
    "mean_daily_return": mu,
    "student_t_scale": scale,
    "degrees_of_freedom": nu,
    "daily_volatility": std,
    "annualized_volatility": std * np.sqrt(252),
    "expected_duration": duration
})

print("\n" + "=" * 70)
print("FITTED STUDENT-T HMM")
print("=" * 70)

print(f"Training log-likelihood: {ll:.4f}")
print(f"AIC: {aic:.4f}")
print(f"BIC: {bic:.4f}")
print(f"Total fitting time: {perf_counter() - total_start:.2f}s")

print("\nRegime parameters:")
print(params.round(5).to_string(index=False))

print("\nTransition matrix:")
print(np.round(P, 6))

# Check whether estimates are close to imposed bounds.
near_bound = [
    j for j, (value, (lower, upper)) in enumerate(
        zip(best.x, bounds)
    )
    if min(value - lower, upper - value) < 1e-3
]

print(f"\nParameters near optimization bounds: {near_bound}")


# --------------------------------------------------
# 6. Save
# --------------------------------------------------

OUTPUT_PARAMS.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_FIT.parent.mkdir(parents=True, exist_ok=True)

params.to_csv(OUTPUT_PARAMS, index=False)

pd.DataFrame(
    P,
    index=["Low", "High"],
    columns=["Low", "High"]
).to_csv(OUTPUT_TRANSITIONS)

pd.DataFrame([{
    "model": "Student-t HMM",
    "states": 2,
    "observations": n,
    "log_likelihood": ll,
    "aic": aic,
    "bic": bic,
    "converged": best.success,
    "optimization_starts": N_STARTS,
    "parameters_near_bounds": str(near_bound)
}]).to_csv(OUTPUT_FIT, index=False)

print("\nSaved fitted parameters and transition matrix.")
