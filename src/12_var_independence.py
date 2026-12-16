"""
12 — VaR Independence and Conditional Coverage

Christoffersen independence and conditional coverage tests.

Also examine VaR exceedances by predicted HMM regime probability.

Evaluation: 2024–2026.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "results" / "monte_carlo_forecasts.csv"
OUTPUT = ROOT / "results" / "var_independence.csv"

df = pd.read_csv(INPUT, parse_dates=["session_date"])
df = df.sort_values("session_date").reset_index(drop=True)

print("=" * 70)
print("VAR INDEPENDENCE AND CONDITIONAL COVERAGE")
print("=" * 70)

print(f"\nObservations: {len(df):,}")

# --------------------------------------------------
# 1. Stable Bernoulli log likelihood
# --------------------------------------------------

def bernoulli_ll(successes, failures, probability):

    if probability <= 0:
        return 0.0 if successes == 0 else -np.inf

    if probability >= 1:
        return 0.0 if failures == 0 else -np.inf

    return (
        successes * np.log(probability)
        + failures * np.log1p(-probability)
    )


# --------------------------------------------------
# 2. Coverage and independence tests
# --------------------------------------------------

def coverage_tests(indicator, alpha):

    x = np.asarray(indicator, dtype=int)
    n = len(x)

    violations = int(x.sum())
    rate = violations / n

    # Kupiec unconditional coverage.
    ll_null = bernoulli_ll(
        violations, n - violations, alpha
    )

    ll_alt = bernoulli_ll(
        violations, n - violations, rate
    )

    lr_uc = max(0.0, 2 * (ll_alt - ll_null))
    p_uc = chi2.sf(lr_uc, 1)

    # Transition counts.
    previous = x[:-1]
    current = x[1:]

    n00 = int(np.sum((previous == 0) & (current == 0)))
    n01 = int(np.sum((previous == 0) & (current == 1)))
    n10 = int(np.sum((previous == 1) & (current == 0)))
    n11 = int(np.sum((previous == 1) & (current == 1)))

    n0 = n00 + n01
    n1 = n10 + n11

    p01 = n01 / n0 if n0 else np.nan
    p11 = n11 / n1 if n1 else np.nan

    pooled = (n01 + n11) / (n - 1)

    ll_ind_null = bernoulli_ll(
        n01 + n11,
        n00 + n10,
        pooled
    )

    ll_ind_alt = (
        bernoulli_ll(n01, n00, p01)
        + bernoulli_ll(n11, n10, p11)
    )

    lr_ind = max(
        0.0,
        2 * (ll_ind_alt - ll_ind_null)
    )

    p_ind = chi2.sf(lr_ind, 1)

    lr_cc = lr_uc + lr_ind
    p_cc = chi2.sf(lr_cc, 2)

    return {
        "observations": n,
        "violations": violations,
        "violation_rate": rate,
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "p01": p01,
        "p11": p11,
        "lr_uc": lr_uc,
        "p_uc": p_uc,
        "lr_ind": lr_ind,
        "p_ind": p_ind,
        "lr_cc": lr_cc,
        "p_cc": p_cc
    }


# --------------------------------------------------
# 3. Evaluate each model and VaR level
# --------------------------------------------------

results = []

for confidence in [95, 99]:

    alpha = 1 - confidence / 100

    print("\n" + "=" * 70)
    print(f"{confidence}% VAR BACKTEST")
    print("=" * 70)

    for model in ["hmm", "baseline"]:

        violations = (
            df["realized_return"].to_numpy()
            < -df[f"{model}_var{confidence}"].to_numpy()
        ).astype(int)

        result = coverage_tests(violations, alpha)

        result["model"] = model
        result["confidence"] = confidence

        results.append(result)

        print(f"\nMODEL: {model.upper()}")
        print(f"Violations: {result['violations']}")
        print(
            f"Violation rate: "
            f"{100 * result['violation_rate']:.4f}%"
        )

        print("\nTransition counts:")
        print(
            f"n00={result['n00']}, "
            f"n01={result['n01']}, "
            f"n10={result['n10']}, "
            f"n11={result['n11']}"
        )

        print(
            f"P(violation | no prior violation): "
            f"{result['p01']:.4f}"
        )

        print(
            f"P(violation | prior violation):    "
            f"{result['p11']:.4f}"
        )

        print("\nLikelihood-ratio tests:")
        print(
            f"Kupiec UC:          "
            f"LR={result['lr_uc']:.4f}, "
            f"p={result['p_uc']:.6f}"
        )

        print(
            f"Independence:       "
            f"LR={result['lr_ind']:.4f}, "
            f"p={result['p_ind']:.6f}"
        )

        print(
            f"Conditional coverage: "
            f"LR={result['lr_cc']:.4f}, "
            f"p={result['p_cc']:.6f}"
        )


# --------------------------------------------------
# 4. HMM violations by predicted probability
# --------------------------------------------------

print("\n" + "=" * 70)
print("HMM VAR VIOLATIONS BY PREDICTED HIGH-REGIME PROBABILITY")
print("=" * 70)

df["probability_group"] = pd.cut(
    df["p_high_predicted"],
    bins=[0, 0.2, 0.5, 0.8, 1.0],
    include_lowest=True
)

for confidence in [95, 99]:

    df["violation"] = (
        df["realized_return"]
        < -df[f"hmm_var{confidence}"]
    ).astype(int)

    grouped = (
        df.groupby("probability_group", observed=True)
        .agg(
            observations=("violation", "size"),
            violations=("violation", "sum"),
            violation_rate=("violation", "mean"),
            mean_predicted_probability=(
                "p_high_predicted", "mean"
            )
        )
    )

    grouped["violation_rate"] *= 100

    print(f"\n{confidence}% HMM VaR:")
    print(grouped.round(4).to_string())


# --------------------------------------------------
# 5. Save results
# --------------------------------------------------

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(OUTPUT, index=False)

print(f"\nSaved: {OUTPUT}")
