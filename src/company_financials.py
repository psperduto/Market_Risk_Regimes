
"""
Corporate Financial Risk Engine

Calculates company-level leverage, liquidity,
cash-flow, and debt-service indicators.

All monetary inputs must use the same units.
For example, all values may be in USD millions.

These indicators are descriptive financial measures,
not calibrated probabilities of default.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class CompanyFinancials:
    name: str
    ticker: str

    total_debt: float
    cash: float
    ebitda: float
    interest_expense: float

    operating_cash_flow: float
    capital_expenditures: float
    debt_due_12m: float

    currency: str = "USD"
    units: str = "millions"


def safe_divide(
    numerator: float,
    denominator: float,
) -> Optional[float]:
    """Avoid invalid financial ratios."""

    if denominator <= 0:
        return None

    return numerator / denominator


def calculate_financial_metrics(
    company: CompanyFinancials,
) -> dict:
    """Calculate corporate financial-risk indicators."""

    net_debt = company.total_debt - company.cash

    free_cash_flow = (
        company.operating_cash_flow
        - company.capital_expenditures
    )

    debt_to_ebitda = safe_divide(
        company.total_debt,
        company.ebitda,
    )

    net_debt_to_ebitda = safe_divide(
        net_debt,
        company.ebitda,
    )

    interest_coverage = safe_divide(
        company.ebitda,
        company.interest_expense,
    )

    liquidity_coverage = safe_divide(
        company.cash + max(free_cash_flow, 0),
        company.debt_due_12m,
    )

    maturity_concentration = safe_divide(
        company.debt_due_12m,
        company.total_debt,
    )

    return {
        "company": company.name,
        "ticker": company.ticker,
        "total_debt": company.total_debt,
        "cash": company.cash,
        "net_debt": net_debt,
        "ebitda": company.ebitda,
        "free_cash_flow": free_cash_flow,
        "debt_to_ebitda": debt_to_ebitda,
        "net_debt_to_ebitda": net_debt_to_ebitda,
        "interest_coverage": interest_coverage,
        "liquidity_coverage": liquidity_coverage,
        "maturity_concentration": maturity_concentration,
    }


if __name__ == "__main__":

    # Illustrative company, USD millions
    company = CompanyFinancials(
        name="Example Corporation",
        ticker="EXAMPLE",
        total_debt=1000,
        cash=150,
        ebitda=250,
        interest_expense=60,
        operating_cash_flow=190,
        capital_expenditures=70,
        debt_due_12m=300,
    )

    metrics = calculate_financial_metrics(company)

    print("\nCORPORATE FINANCIAL RISK METRICS")
    print("-" * 45)

    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric}: {value:,.3f}")
        else:
            print(f"{metric}: {value}")
