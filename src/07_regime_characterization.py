"""
07 — HMM Regime Characterization

Analyze SPY return distributions conditional on
filtered HMM volatility regimes.

Training: 2016–2023
Testing:  2024–2026

Risk statistics are descriptive, not forecasts.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "spy_hmm_filtered.parquet"
OUTPUT = ROOT / "results" / "regime_characterization.csv"

df = pd.read_parquet(INPUT)
df["session_date"] = pd.to_datetime(df["session_date"])
df = df.sort_values("session_date").reset_index(drop=True)


def historical_risk(returns, alpha):
    """Historical VaR and ES in percentage-point log losses."""
    losses = -np.asarray(returns, dtype=float)
    var = np.quantile(losses, alpha)
    es = losses[losses >= var].mean()
    return var, es


def weighted_quantile(values, weights, q):
    """Weighted empirical quantile."""
    order = np.argsort(values)
    x = np.asarray(values)[order]
    w = np.asarray(weights)[order]

    cumulative = np.cumsum(w) / w.sum()
    return np.interp(q, cumulative, x)


def weighted_statistics(returns, weights):
    """Probability-weighted return distribution statistics."""
    x = np.asarray(returns, dtype=float)
    w = np.asarray(weights, dtype=float)

    w = w / w.sum()

    mean = np.sum(w * x)
    variance = np.sum(w * (x - mean) ** 2)
    std = np.sqrt(variance)

    skewness = np.sum(w * (x - mean) ** 3) / std ** 3
    excess_kurt = np.sum(w * (x - mean) ** 4) / std ** 4 - 3

    losses = -x

    results = {
        "mean": mean,
        "std": std,
        "skewness": skewness,
        "excess_kurtosis": excess_kurt,
    }

    for alpha in [0.95, 0.99]:
        var = weighted_quantile(losses, w, alpha)

        tail = losses >= var
        es = np.sum(w[tail] * losses[tail]) / np.sum(w[tail])

        results[f"VaR_{int(alpha * 100)}"] = var
        results[f"ES_{int(alpha * 100)}"] = es

    return results


def hard_statistics(returns):
    """Descriptive statistics for hard-assigned observations."""
    x = np.asarray(returns, dtype=float)

    results = {
        "count": len(x),
        "mean": x.mean(),
        "std": x.std(ddof=1),
        "skewness": skew(x, bias=False),
        "excess_kurtosis": kurtosis(x, fisher=True, bias=False),
    }

    for alpha in [0.95, 0.99]:
        var, es = historical_risk(x, alpha)
        results[f"VaR_{int(alpha * 100)}"] = var
        results[f"ES_{int(alpha * 100)}"] = es

    return results


print("=" * 65)
print("HMM REGIME CHARACTERIZATION")
print("=" * 65)

all_results = []

periods = {
    "TRAINING": df["session_date"] < "2024-01-01",
    "TESTING": df["session_date"] >= "2024-01-01",
}

for period_name, mask in periods.items():

    subset = df.loc[mask].copy()

    print(f"\n{'=' * 65}")
    print(period_name)
    print(f"{'=' * 65}")

    print("\nUNCONDITIONAL RETURN DISTRIBUTION")

    unconditional = hard_statistics(subset["log_return"])

    print(
        pd.Series(unconditional)
        .round(4)
        .to_string()
    )

    for regime in [0, 1]:

        name = "LOW VOLATILITY" if regime == 0 else "HIGH VOLATILITY"

        hard = subset.loc[
            subset["hmm_regime"] == regime,
            "log_return"
        ]

        probability_column = (
            "p_low_filtered" if regime == 0
            else "p_high_filtered"
        )

        weights = subset[probability_column].to_numpy()

        print(f"\nREGIME {regime}: {name}")

        print("\nHard classification:")
        hard_result = hard_statistics(hard)

        print(
            pd.Series(hard_result)
            .round(4)
            .to_string()
        )

        print("\nProbability-weighted classification:")
        weighted_result = weighted_statistics(
            subset["log_return"],
            weights
        )

        print(
            pd.Series(weighted_result)
            .round(4)
            .to_string()
        )

        all_results.append({
            "period": period_name,
            "regime": regime,
            "classification": "hard",
            **hard_result
        })

        all_results.append({
            "period": period_name,
            "regime": regime,
            "classification": "weighted",
            "count": weights.sum(),
            **weighted_result
        })

    print("\nKURTOSIS COMPARISON")

    low = subset.loc[
        subset["hmm_regime"] == 0, "log_return"
    ]

    high = subset.loc[
        subset["hmm_regime"] == 1, "log_return"
    ]

    print(
        f"Unconditional excess kurtosis: "
        f"{kurtosis(subset['log_return'], fisher=True):.4f}"
    )

    print(
        f"Low-regime excess kurtosis:  "
        f"{kurtosis(low, fisher=True):.4f}"
    )

    print(
        f"High-regime excess kurtosis: "
        f"{kurtosis(high, fisher=True):.4f}"
    )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

pd.DataFrame(all_results).to_csv(OUTPUT, index=False)

print(f"\nSaved results: {OUTPUT}")
