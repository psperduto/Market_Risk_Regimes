
"""
Historical Corporate Credit-Spread Scenarios

Uses observed IG/HY credit spreads and SPY HMM regime
classifications to construct descriptive refinancing
risk scenarios.

These are historical conditional distributions,
not validated predictive forecasts.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CREDIT_DATA = (
    ROOT
    / "data"
    / "processed"
    / "spy_corporate_credit_aligned.parquet"
)


def load_credit_data() -> pd.DataFrame:
    """Load the aligned SPY regime and credit-market dataset."""

    if not CREDIT_DATA.exists():
        raise FileNotFoundError(
            f"Credit dataset not found: {CREDIT_DATA}"
        )

    df = pd.read_parquet(CREDIT_DATA)
    df["session_date"] = pd.to_datetime(df["session_date"])

    return df.sort_values("session_date").reset_index(drop=True)


def calculate_forward_spreads(
    df: pd.DataFrame,
    horizons=(5, 21),
) -> pd.DataFrame:
    """Calculate forward IG/HY spread changes in basis points."""

    result = df.copy()

    for spread in ["ig_oas", "hy_oas"]:
        for horizon in horizons:

            result[f"{spread}_change_{horizon}d"] = (
                result[spread].shift(-horizon)
                - result[spread]
            ) * 100.0

    result["regime"] = result["t_hmm_regime"].map({
        0: "Low Volatility",
        1: "High Volatility",
    })

    return result


def summarize_credit_scenarios(
    df: pd.DataFrame,
    horizons=(5, 21),
) -> pd.DataFrame:
    """Calculate regime-conditioned credit-spread scenarios."""

    records = []

    for spread in ["ig_oas", "hy_oas"]:
        for horizon in horizons:

            change_col = f"{spread}_change_{horizon}d"

            valid = df.dropna(
                subset=[change_col, spread, "regime"]
            )

            for regime, group in valid.groupby("regime"):

                changes = group[change_col]

                records.append({
                    "credit_category": (
                        "Investment Grade"
                        if spread == "ig_oas"
                        else "High Yield"
                    ),
                    "spread": spread,
                    "horizon": horizon,
                    "regime": regime,
                    "observations": len(changes),
                    "mean_change_bps": changes.mean(),
                    "std_change_bps": changes.std(),
                    "p50_change_bps": changes.quantile(0.50),
                    "p95_change_bps": changes.quantile(0.95),
                    "p99_change_bps": changes.quantile(0.99),
                })

    return pd.DataFrame(records)


if __name__ == "__main__":

    credit_data = load_credit_data()

    forward_data = calculate_forward_spreads(
        credit_data
    )

    scenario_summary = summarize_credit_scenarios(
        forward_data
    )

    print("\nHISTORICAL REGIME-CONDITIONED CREDIT SCENARIOS")
    print("-" * 65)

    print(
        scenario_summary[
            [
                "credit_category",
                "horizon",
                "regime",
                "observations",
                "p95_change_bps",
                "p99_change_bps",
            ]
        ].round(2).to_string(index=False)
    )
