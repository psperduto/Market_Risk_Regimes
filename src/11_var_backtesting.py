"""
11 — Out-of-Sample VaR Backtesting

Compare Gaussian HMM and fixed Gaussian benchmark:
- Exceedance counts and rates
- Kupiec unconditional coverage test
- Quantile (pinball) loss

Evaluation: 2024–2026
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "results" / "monte_carlo_forecasts.csv"
OUTPUT = ROOT / "results" / "var_backtesting.csv"

df = pd.read_csv(INPUT, parse_dates=["session_date"])
df = df.sort_values("session_date").reset_index(drop=True)

def kupiec_test(exceedances, n, alpha):
    """Likelihood-ratio test of unconditional VaR coverage."""
    x = int(exceedances)
    observed = x / n

    def log_term(count, probability):
        if count == 0:
            return 0.0
        if probability <= 0:
            return -np.inf
        return count * np.log(probability)

    log_null = (
        log_term(x, alpha)
        + log_term(n - x, 1 - alpha)
    )

    log_alt = (
        log_term(x, observed)
        + log_term(n - x, 1 - observed)
    )

    statistic = max(0.0, 2 * (log_alt - log_null))
    p_value = chi2.sf(statistic, df=1)

    return statistic, p_value

def quantile_loss(returns, var, alpha):
    """Pinball loss for the lower alpha return quantile."""
    q = -var
    error = returns - q
    return np.mean(
        np.maximum(alpha * error, (alpha - 1) * error)
    )

print("=" * 70)
print("OUT-OF-SAMPLE VALUE AT RISK BACKTESTING")
print("=" * 70)

print(f"\nEvaluation observations: {len(df):,}")
print(
    f"Period: {df['session_date'].min().date()} "
    f"to {df['session_date'].max().date()}"
)

records = []

for confidence in [95, 99]:

    alpha = 1 - confidence / 100

    print("\n" + "=" * 70)
    print(f"{confidence}% VALUE AT RISK")
    print("=" * 70)

    print(
        f"\nExpected exceedances: "
        f"{len(df) * alpha:.2f}"
    )

    for model in ["hmm", "baseline"]:

        var = df[f"{model}_var{confidence}"].to_numpy()
        returns = df["realized_return"].to_numpy()

        exceedance = returns < -var

        count = int(exceedance.sum())
        rate = exceedance.mean()

        lr, p_value = kupiec_test(
            count, len(df), alpha
        )

        loss = quantile_loss(
            returns, var, alpha
        )

        records.append({
            "model": model,
            "confidence": confidence,
            "observations": len(df),
            "expected_exceedances": len(df) * alpha,
            "actual_exceedances": count,
            "exceedance_rate": rate,
            "kupiec_lr": lr,
            "kupiec_p_value": p_value,
            "quantile_loss": loss
        })

        print(f"\nModel: {model.upper()}")
        print(f"  Exceedances:      {count}")
        print(f"  Exceedance rate:  {100 * rate:.4f}%")
        print(f"  Expected rate:    {100 * alpha:.2f}%")
        print(f"  Kupiec LR:        {lr:.4f}")
        print(f"  Kupiec p-value:   {p_value:.6f}")
        print(f"  Quantile loss:    {loss:.6f}")

    # Display dates of HMM violations.
    hmm_var = df[f"hmm_var{confidence}"]

    violations = df.loc[
        df["realized_return"] < -hmm_var,
        [
            "session_date",
            "realized_return",
            f"hmm_var{confidence}",
            f"baseline_var{confidence}",
            "p_high_predicted"
        ]
    ]

    print(f"\nHMM {confidence}% VaR EXCEEDANCE DATES")
    print(
        violations.round(4).to_string(index=False)
    )

results = pd.DataFrame(records)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(OUTPUT, index=False)

print("\n" + "=" * 70)
print("COMPARATIVE SUMMARY")
print("=" * 70)

print(results.round(6).to_string(index=False))
print(f"\nSaved: {OUTPUT}")
