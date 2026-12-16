"""
09 — Regime Predictive Comparison

Out-of-sample statistical comparison of:
1. HMM hard classification
2. Historical-volatility threshold
3. Continuous HMM high-regime probability

Evaluation: 2024–2026
HAC-robust inference with 5 lags.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "spy_hmm_filtered.parquet"
OUTPUT = ROOT / "results" / "regime_predictive_comparison.csv"

df = pd.read_parquet(INPUT)
df["session_date"] = pd.to_datetime(df["session_date"])
df = df.sort_values("session_date").reset_index(drop=True)

# --------------------------------------------------
# 1. Construct strictly forward-looking outcomes
# --------------------------------------------------

df["next_return"] = df["log_return"].shift(-1)
df["next_abs_return"] = df["next_return"].abs()
df["next_squared_return"] = df["next_return"] ** 2
df["next_loss_2pct"] = (
    df["next_return"] < -2.0
).astype(float)

test = df.loc[
    (df["session_date"] >= "2024-01-01")
    & df["next_return"].notna()
    & df["threshold_regime"].notna()
].copy()

test["threshold_regime"] = test["threshold_regime"].astype(int)

print("=" * 70)
print("OUT-OF-SAMPLE REGIME PREDICTIVE COMPARISON")
print("=" * 70)

print(f"\nObservations: {len(test):,}")

# --------------------------------------------------
# 2. Regression helper
# --------------------------------------------------

results = []

def fit_hac_model(name, outcome, predictors):

    X = sm.add_constant(
        test[predictors].astype(float),
        has_constant="add"
    )

    y = test[outcome].astype(float)

    model = sm.OLS(y, X).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": 5}
    )

    print(f"\n{'-' * 70}")
    print(f"{name}")
    print(f"Outcome: {outcome}")
    print(f"Predictors: {predictors}")
    print(f"{'-' * 70}")

    print(
        pd.DataFrame({
            "coefficient": model.params,
            "std_error": model.bse,
            "t_stat": model.tvalues,
            "p_value": model.pvalues,
            "ci_lower": model.conf_int()[0],
            "ci_upper": model.conf_int()[1]
        }).round(6).to_string()
    )

    print(f"\nR-squared: {model.rsquared:.5f}")

    for variable in model.params.index:
        results.append({
            "model": name,
            "outcome": outcome,
            "variable": variable,
            "coefficient": model.params[variable],
            "std_error": model.bse[variable],
            "t_stat": model.tvalues[variable],
            "p_value": model.pvalues[variable],
            "ci_lower": model.conf_int().loc[variable, 0],
            "ci_upper": model.conf_int().loc[variable, 1],
            "r_squared": model.rsquared
        })

# --------------------------------------------------
# 3. Absolute-return regressions
# --------------------------------------------------

fit_hac_model(
    "HMM only",
    "next_abs_return",
    ["hmm_regime"]
)

fit_hac_model(
    "Threshold only",
    "next_abs_return",
    ["threshold_regime"]
)

fit_hac_model(
    "HMM + Threshold",
    "next_abs_return",
    ["hmm_regime", "threshold_regime"]
)

fit_hac_model(
    "HMM Probability + Threshold",
    "next_abs_return",
    ["p_high_filtered", "threshold_regime"]
)

# --------------------------------------------------
# 4. Squared-return regressions
# --------------------------------------------------

fit_hac_model(
    "HMM + Threshold — Squared Returns",
    "next_squared_return",
    ["hmm_regime", "threshold_regime"]
)

# --------------------------------------------------
# 5. Tail-loss probability regression
# --------------------------------------------------

# Linear probability model, with HAC inference.
# This is exploratory because large losses are rare.

fit_hac_model(
    "HMM + Threshold — Tail Loss",
    "next_loss_2pct",
    ["hmm_regime", "threshold_regime"]
)

# --------------------------------------------------
# 6. Classification disagreement
# --------------------------------------------------

print("\n" + "=" * 70)
print("CLASSIFIER AGREEMENT")
print("=" * 70)

agreement = pd.crosstab(
    test["hmm_regime"],
    test["threshold_regime"],
    margins=True
)

print(agreement.to_string())

print("\nNEXT-DAY ABSOLUTE RETURN BY CLASSIFIER COMBINATION")

combination = (
    test.groupby(["hmm_regime", "threshold_regime"])
    .agg(
        observations=("next_return", "size"),
        mean_abs_return=("next_abs_return", "mean"),
        mean_squared_return=("next_squared_return", "mean")
    )
)

print(combination.round(4).to_string())

# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(OUTPUT, index=False)

print(f"\nSaved: {OUTPUT}")
