
"""
Corporate refinancing stress testing.

Integrates company financial statements with historical
credit-spread scenarios conditioned on SPY Student-t HMM regimes.

Historical quantiles are descriptive stress scenarios,
not calibrated predictive intervals.
"""

from dataclasses import dataclass

import pandas as pd

from src.company_financials import (
    CompanyFinancials,
    calculate_financial_metrics,
)

from src.credit_scenarios import (
    load_credit_data,
    calculate_forward_spreads,
    summarize_credit_scenarios,
)


@dataclass
class StressAssumptions:
    credit_category: str = "High Yield"
    regime: str = "High Volatility"
    horizon: int = 21

    treasury_yield_pct: float = 4.30
    firm_premium_pct: float = 0.0
    treasury_change_bps: float = 0.0

    existing_maturing_debt_rate_pct: float = 5.0

    available_cash_fraction: float = 0.50
    available_fcf_fraction: float = 0.50

    ebitda_decline_pct: float = 10.0
    minimum_interest_coverage: float = 2.0


def get_market_scenarios(
    credit_category: str,
    regime: str,
    horizon: int,
) -> dict:

    if credit_category not in (
        "Investment Grade",
        "High Yield",
    ):
        raise ValueError("Invalid credit category.")

    if regime not in (
        "Low Volatility",
        "High Volatility",
    ):
        raise ValueError("Invalid regime.")

    if horizon not in (5, 21):
        raise ValueError("Horizon must be 5 or 21 sessions.")

    credit = load_credit_data()

    forward = calculate_forward_spreads(
        credit,
        horizons=(horizon,),
    )

    summary = summarize_credit_scenarios(
        forward,
        horizons=(horizon,),
    )

    selected = summary[
        (summary["credit_category"] == credit_category)
        & (summary["regime"] == regime)
        & (summary["horizon"] == horizon)
    ]

    if selected.empty:
        raise ValueError("No matching historical scenarios.")

    row = selected.iloc[0]

    spread_col = (
        "ig_oas"
        if credit_category == "Investment Grade"
        else "hy_oas"
    )

    latest = (
        credit.dropna(subset=[spread_col])
        .sort_values("session_date")
        .iloc[-1]
    )

    return {
        "latest_spread_pct": float(latest[spread_col]),
        "latest_spread_date": latest["session_date"],
        "median_change_bps": float(row["p50_change_bps"]),
        "p95_change_bps": float(row["p95_change_bps"]),
        "p99_change_bps": float(row["p99_change_bps"]),
        "observations": int(row["observations"]),
    }


def validate_assumptions(
    company: CompanyFinancials,
    assumptions: StressAssumptions,
):

    nonnegative_fields = {
        "total_debt": company.total_debt,
        "cash": company.cash,
        "interest_expense": company.interest_expense,
        "debt_due_12m": company.debt_due_12m,
    }

    for name, value in nonnegative_fields.items():
        if value < 0:
            raise ValueError(f"{name} cannot be negative.")

    if company.debt_due_12m > company.total_debt:
        raise ValueError(
            "Debt due within 12 months exceeds total debt."
        )

    for name in (
        "available_cash_fraction",
        "available_fcf_fraction",
    ):
        value = getattr(assumptions, name)

        if not 0 <= value <= 1:
            raise ValueError(
                f"{name} must be between 0 and 1."
            )

    if not 0 <= assumptions.ebitda_decline_pct <= 100:
        raise ValueError(
            "EBITDA decline must be between 0 and 100%."
        )

    if assumptions.minimum_interest_coverage <= 0:
        raise ValueError(
            "Minimum interest coverage must be positive."
        )

    if assumptions.existing_maturing_debt_rate_pct < 0:
        raise ValueError(
            "Existing debt rate cannot be negative."
        )

    if company.interest_expense < (
        company.debt_due_12m
        * assumptions.existing_maturing_debt_rate_pct
        / 100
    ):
        raise ValueError(
            "Interest on maturing debt exceeds reported "
            "total interest expense. Check the existing "
            "maturing debt rate and financial inputs."
        )


def run_corporate_stress_test(
    company: CompanyFinancials,
    assumptions: StressAssumptions,
) -> dict:

    validate_assumptions(company, assumptions)

    financials = calculate_financial_metrics(company)

    market = get_market_scenarios(
        credit_category=assumptions.credit_category,
        regime=assumptions.regime,
        horizon=assumptions.horizon,
    )

    # --------------------------------------------------------
    # REFINANCING REQUIREMENT
    # --------------------------------------------------------

    free_cash_flow = financials["free_cash_flow"]

    available_cash = (
        company.cash
        * assumptions.available_cash_fraction
    )

    available_fcf = (
        max(free_cash_flow, 0.0)
        * assumptions.available_fcf_fraction
    )

    available_resources = available_cash + available_fcf

    debt_maturing = company.debt_due_12m

    debt_repaid_internally = min(
        debt_maturing,
        available_resources,
    )

    refinancing_need = max(
        debt_maturing - debt_repaid_internally,
        0.0,
    )

    # --------------------------------------------------------
    # EXISTING DEBT INTEREST
    # --------------------------------------------------------

    retired_interest = (
        debt_maturing
        * assumptions.existing_maturing_debt_rate_pct
        / 100
    )

    remaining_interest = (
        company.interest_expense - retired_interest
    )

    # --------------------------------------------------------
    # STRESSED EBITDA
    # --------------------------------------------------------

    stressed_ebitda = (
        company.ebitda
        * (1 - assumptions.ebitda_decline_pct / 100)
    )

    # --------------------------------------------------------
    # CRITICAL REFINANCING RATE
    # --------------------------------------------------------

    minimum_coverage = (
        assumptions.minimum_interest_coverage
    )

    maximum_allowable_interest = (
        stressed_ebitda / minimum_coverage
    )

    if refinancing_need > 0:

        critical_rate_pct = (
            (
                maximum_allowable_interest
                - remaining_interest
            )
            / refinancing_need
            * 100
        )

    else:
        critical_rate_pct = None

    # --------------------------------------------------------
    # MARKET SCENARIOS
    # --------------------------------------------------------

    scenario_changes = {
        "Baseline": 0.0,
        "Historical Median": market["median_change_bps"],
        "95th Percentile": market["p95_change_bps"],
        "99th Percentile": market["p99_change_bps"],
    }

    baseline_rate_pct = (
        assumptions.treasury_yield_pct
        + market["latest_spread_pct"]
        + assumptions.firm_premium_pct
    )

    scenario_results = []

    for scenario_name, spread_change in (
        scenario_changes.items()
    ):

        treasury_change = (
            0.0
            if scenario_name == "Baseline"
            else assumptions.treasury_change_bps
        )

        borrowing_rate_pct = (
            baseline_rate_pct
            + (treasury_change + spread_change) / 100
        )

        new_interest = (
            refinancing_need
            * borrowing_rate_pct
            / 100
        )

        total_interest = (
            remaining_interest + new_interest
        )

        coverage = (
            stressed_ebitda / total_interest
            if total_interest > 0
            else None
        )

        coverage_breach = (
            coverage is not None
            and coverage < minimum_coverage
        )

        scenario_results.append({
            "scenario": scenario_name,
            "spread_change_bps": spread_change,
            "borrowing_rate_pct": borrowing_rate_pct,
            "new_annual_interest": new_interest,
            "total_annual_interest": total_interest,
            "stressed_ebitda": stressed_ebitda,
            "interest_coverage": coverage,
            "coverage_breach": coverage_breach,
        })

    results_df = pd.DataFrame(scenario_results)

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    return {
        "company": company.name,
        "ticker": company.ticker,
        "market_regime": assumptions.regime,
        "credit_category": assumptions.credit_category,
        "horizon": assumptions.horizon,
        "available_resources": available_resources,
        "debt_due_12m": debt_maturing,
        "debt_repaid_internally": debt_repaid_internally,
        "refinancing_need": refinancing_need,
        "retired_interest": retired_interest,
        "remaining_interest": remaining_interest,
        "stressed_ebitda": stressed_ebitda,
        "critical_rate_pct": critical_rate_pct,
        "market_scenarios": market,
        "scenarios": results_df,
    }


if __name__ == "__main__":

    company = CompanyFinancials(
        name="Example Corporation",
        ticker="EXAMPLE",
        total_debt=1000.0,
        cash=150.0,
        ebitda=250.0,
        interest_expense=60.0,
        operating_cash_flow=190.0,
        capital_expenditures=70.0,
        debt_due_12m=300.0,
    )

    assumptions = StressAssumptions(
        credit_category="High Yield",
        regime="High Volatility",
        horizon=21,
        treasury_yield_pct=4.30,
        existing_maturing_debt_rate_pct=5.0,
        available_cash_fraction=0.50,
        available_fcf_fraction=0.50,
        ebitda_decline_pct=10.0,
        minimum_interest_coverage=2.0,
    )

    results = run_corporate_stress_test(
        company,
        assumptions,
    )

    print("\nCORPORATE REFINANCING STRESS TEST")
    print("-" * 65)

    print("Company:", results["company"])
    print("Market regime:", results["market_regime"])
    print("Credit category:", results["credit_category"])

    print(
        f"Debt maturing: "
        f"${results['debt_due_12m']:,.2f}M"
    )

    print(
        f"Available resources: "
        f"${results['available_resources']:,.2f}M"
    )

    print(
        f"Debt repaid internally: "
        f"${results['debt_repaid_internally']:,.2f}M"
    )

    print(
        f"External refinancing need: "
        f"${results['refinancing_need']:,.2f}M"
    )

    print(
        f"Interest removed on retired debt: "
        f"${results['retired_interest']:,.2f}M"
    )

    print(
        f"Remaining existing interest: "
        f"${results['remaining_interest']:,.2f}M"
    )

    critical = results["critical_rate_pct"]

    if critical is not None:
        print(
            f"Critical refinancing rate: {critical:.2f}%"
        )
    else:
        print(
            "Critical refinancing rate: N/A "
            "(no external refinancing required)"
        )

    print("\nMARKET SCENARIOS")
    print("-" * 65)

    print(results["market_scenarios"])

    print("\nCOMPANY STRESS RESULTS")
    print("-" * 65)

    display_columns = [
        "scenario",
        "spread_change_bps",
        "borrowing_rate_pct",
        "new_annual_interest",
        "total_annual_interest",
        "interest_coverage",
        "coverage_breach",
    ]

    print(
        results["scenarios"][display_columns].to_string(
            index=False,
            col_space=18,
            float_format=lambda x: f"{x:,.3f}",
        )
    )
