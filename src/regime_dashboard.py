
"""
Student-t HMM regime data for the Corporate Risk dashboard.

Loads previously estimated model results.
Does not refit the HMM.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FILTERED_PATH = (
    ROOT
    / "data"
    / "processed"
    / "spy_student_t_hmm_filtered.parquet"
)


# Previously estimated two-state Student-t HMM.
# State 0 = low volatility; State 1 = high volatility.
#
# These parameters are fixed research estimates,
# not automatically updated market estimates.

TRANSITION_MATRIX = np.array([
    [0.982759, 0.017241],
    [0.025104, 0.974896],
])


def load_regime_history() -> pd.DataFrame:
    """Load the saved HMM filtered probability history."""

    if not FILTERED_PATH.exists():
        raise FileNotFoundError(
            f"HMM results not found: {FILTERED_PATH}"
        )

    df = pd.read_parquet(FILTERED_PATH)

    required = [
        "session_date",
        "t_p_low_filtered",
        "t_p_high_filtered",
        "t_hmm_regime",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing HMM columns: {missing}"
        )

    df["session_date"] = pd.to_datetime(
        df["session_date"]
    )

    df = df.sort_values(
        "session_date"
    ).reset_index(drop=True)

    return df


def latest_regime_summary(df: pd.DataFrame) -> dict:
    """Return the latest available filtered regime estimate."""

    latest = df.iloc[-1]

    p_low = float(latest["t_p_low_filtered"])
    p_high = float(latest["t_p_high_filtered"])

    regime = (
        "High Volatility"
        if p_high >= p_low
        else "Low Volatility"
    )

    return {
        "date": latest["session_date"],
        "regime": regime,
        "p_low": p_low,
        "p_high": p_high,
    }


def expected_regime_durations() -> dict:
    """Expected regime durations in trading sessions."""

    return {
        "Low Volatility": (
            1 / (1 - TRANSITION_MATRIX[0, 0])
        ),
        "High Volatility": (
            1 / (1 - TRANSITION_MATRIX[1, 1])
        ),
    }


def stationary_distribution() -> dict:
    """Long-run probabilities implied by the transition matrix."""

    eigenvalues, eigenvectors = np.linalg.eig(
        TRANSITION_MATRIX.T
    )

    index = np.argmin(
        np.abs(eigenvalues - 1)
    )

    probabilities = np.real(
        eigenvectors[:, index]
    )

    probabilities = (
        probabilities / probabilities.sum()
    )

    return {
        "Low Volatility": float(probabilities[0]),
        "High Volatility": float(probabilities[1]),
    }


if __name__ == "__main__":

    history = load_regime_history()

    latest = latest_regime_summary(history)

    durations = expected_regime_durations()

    stationary = stationary_distribution()

    print("\nSTUDENT-T HMM MARKET REGIME")
    print("-" * 50)

    print("Latest Date:", latest["date"].date())
    print("Current Regime:", latest["regime"])

    print(
        "Low-Volatility Probability:",
        f"{latest['p_low']:.4%}",
    )

    print(
        "High-Volatility Probability:",
        f"{latest['p_high']:.4%}",
    )

    print("\nEXPECTED REGIME DURATIONS")

    for regime, duration in durations.items():
        print(f"{regime}: {duration:.2f} sessions")

    print("\nSTATIONARY DISTRIBUTION")

    for regime, probability in stationary.items():
        print(f"{regime}: {probability:.2%}")
