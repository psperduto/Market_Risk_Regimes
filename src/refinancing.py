
"""
Corporate Refinancing Risk Model

Calculates baseline and scenario-based borrowing costs.

Conventions:
- Principal is expressed in dollars.
- Treasury yields and credit spreads are in percentage points.
- Changes in yields and spreads are in basis points.

Example:
    Treasury yield = 4.30
    Credit spread = 3.00
    Spread change = 100 bps (1 percentage point)
"""


def refinancing_rate(
    treasury_yield_pct: float,
    credit_spread_pct: float,
    firm_premium_pct: float = 0.0,
) -> float:
    """Calculate the annual refinancing rate in percent."""

    return (
        treasury_yield_pct
        + credit_spread_pct
        + firm_premium_pct
    )


def annual_interest_expense(
    principal: float,
    borrowing_rate_pct: float,
) -> float:
    """Calculate annual interest expense on fixed-rate debt."""

    if principal < 0:
        raise ValueError("Principal cannot be negative.")

    return principal * borrowing_rate_pct / 100.0


def refinancing_scenario(
    principal: float,
    treasury_yield_pct: float,
    credit_spread_pct: float,
    firm_premium_pct: float = 0.0,
    treasury_change_bps: float = 0.0,
    spread_change_bps: float = 0.0,
) -> dict:
    """
    Compare baseline and stressed corporate refinancing costs.
    """

    if principal < 0:
        raise ValueError("Principal cannot be negative.")

    # Baseline borrowing rate
    baseline_rate = refinancing_rate(
        treasury_yield_pct,
        credit_spread_pct,
        firm_premium_pct,
    )

    # Convert basis-point changes into percentage points
    treasury_change_pct = treasury_change_bps / 100.0
    spread_change_pct = spread_change_bps / 100.0

    # Scenario borrowing rate
    scenario_rate = (
        baseline_rate
        + treasury_change_pct
        + spread_change_pct
    )

    # Calculate annual interest expenses
    baseline_interest = annual_interest_expense(
        principal,
        baseline_rate,
    )

    scenario_interest = annual_interest_expense(
        principal,
        scenario_rate,
    )

    # Incremental annual financing cost
    additional_interest = (
        scenario_interest - baseline_interest
    )

    return {
        "principal": principal,
        "baseline_rate_pct": baseline_rate,
        "scenario_rate_pct": scenario_rate,
        "baseline_annual_interest": baseline_interest,
        "scenario_annual_interest": scenario_interest,
        "additional_annual_interest": additional_interest,
    }


if __name__ == "__main__":

    # Example: $500 million high-yield refinancing
    result = refinancing_scenario(
        principal=500_000_000,
        treasury_yield_pct=4.30,
        credit_spread_pct=3.00,
        firm_premium_pct=0.0,
        treasury_change_bps=0.0,
        spread_change_bps=100.0,
    )

    print("\nCORPORATE REFINANCING SCENARIO")
    print("-" * 45)

    for key, value in result.items():
        print(f"{key}: {value:,.2f}")
