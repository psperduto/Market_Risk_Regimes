
"""
Company financial data retrieval and validation.

Source: Yahoo Finance via yfinance.

Financial statement amounts are reported in millions
of the company's financial reporting currency.

Missing values remain None.
"""

import pandas as pd
import yfinance as yf


MILLION = 1_000_000


FINANCIAL_FIELDS = {
    "total_debt": {
        "statement": "balance",
        "candidates": ["Total Debt"],
    },
    "cash": {
        "statement": "balance",
        "candidates": [
            "Cash And Cash Equivalents",
            "Cash Cash Equivalents And Short Term Investments",
            "Cash Financial",
        ],
    },
    "ebitda": {
        "statement": "income",
        "candidates": ["EBITDA", "Normalized EBITDA"],
    },
    "interest_expense": {
        "statement": "income",
        "candidates": [
            "Interest Expense",
            "Interest Expense Non Operating",
        ],
    },
    "operating_cash_flow": {
        "statement": "cashflow",
        "candidates": [
            "Operating Cash Flow",
            "Cash Flow From Continuing Operating Activities",
        ],
    },
    "capital_expenditures": {
        "statement": "cashflow",
        "candidates": [
            "Capital Expenditure",
            "Capital Expenditures",
        ],
    },
    "debt_due_12m": {
        "statement": "balance",
        "candidates": [
            "Current Debt",
            "Current Debt And Capital Lease Obligation",
            "Current Portion Of Long Term Debt",
        ],
    },
}


def latest_statement_period(statement):
    """Return the most recent fiscal date in a statement."""

    if statement is None or statement.empty:
        return None

    dates = pd.to_datetime(
        statement.columns,
        errors="coerce",
    )

    dates = dates[~pd.isna(dates)]

    if len(dates) == 0:
        return None

    return pd.Timestamp(dates.max()).strftime("%Y-%m-%d")


def extract_financial_field(statement, candidates):
    """
    Extract a financial value and its reporting date.

    Returns:
        value, fiscal_date, source_row
    """

    if statement is None or statement.empty:
        return None, None, None

    columns = sorted(
        statement.columns,
        key=lambda x: pd.Timestamp(x),
        reverse=True,
    )

    for column in columns:
        for row in candidates:

            if row not in statement.index:
                continue

            raw_value = statement.loc[row, column]

            if isinstance(raw_value, pd.Series):
                raw_value = raw_value.iloc[0]

            value = pd.to_numeric(
                raw_value,
                errors="coerce",
            )

            if pd.isna(value):
                continue

            return (
                float(value) / MILLION,
                pd.Timestamp(column).strftime("%Y-%m-%d"),
                row,
            )

    return None, None, None


def fetch_company_financials(ticker_symbol: str) -> dict:
    """Retrieve company financials with reporting metadata."""

    symbol = ticker_symbol.strip().upper()

    if not symbol:
        raise ValueError("Ticker symbol cannot be empty.")

    ticker = yf.Ticker(symbol)

    statements = {
        "income": ticker.income_stmt,
        "balance": ticker.balance_sheet,
        "cashflow": ticker.cashflow,
    }

    if all(statement.empty for statement in statements.values()):
        raise ValueError(
            f"No financial statements found for {symbol}."
        )

    try:
        info = ticker.info or {}
    except Exception:
        info = {}

    values = {}
    metadata = {}

    for field, specification in FINANCIAL_FIELDS.items():

        statement = statements[specification["statement"]]

        value, fiscal_date, source_row = extract_financial_field(
            statement,
            specification["candidates"],
        )

        if field in ("interest_expense", "capital_expenditures"):
            if value is not None:
                value = abs(value)

        values[field] = value

        metadata[field] = {
            "fiscal_date": fiscal_date,
            "source_statement": specification["statement"],
            "source_row": source_row,
            "available": value is not None,
        }

    sector = info.get("sector", "Unknown")
    industry = info.get("industry", "Unknown")

    financial_sector = (
        sector == "Financial Services"
    )

    return {
        "name": info.get("longName", symbol),
        "ticker": symbol,
        "currency": info.get("financialCurrency", "Unknown"),
        "units": "millions",
        "sector": sector,
        "industry": industry,
        "financial_sector": financial_sector,
        "values": values,
        "metadata": metadata,
        "statement_periods": {
            key: latest_statement_period(statement)
            for key, statement in statements.items()
        },
    }


def validate_company_data(company_data: dict) -> dict:
    """Check completeness and reporting-period consistency."""

    values = company_data["values"]
    metadata = company_data["metadata"]

    missing_fields = [
        field
        for field, value in values.items()
        if value is None
    ]

    periods = {
        metadata[field]["fiscal_date"]
        for field in values
        if metadata[field]["fiscal_date"] is not None
    }

    period_mismatch = len(periods) > 1

    warnings = []

    if missing_fields:
        warnings.append(
            "Missing financial fields: "
            + ", ".join(missing_fields)
        )

    if period_mismatch:
        warnings.append(
            "Financial values originate from different "
            "reporting dates. Balance sheet and annual "
            "income/cash-flow periods should be reviewed."
        )

    if company_data["financial_sector"]:
        warnings.append(
            "Financial-sector company: standard industrial "
            "leverage and liquidity ratios may not apply."
        )

    return {
        "complete": len(missing_fields) == 0,
        "missing_fields": missing_fields,
        "period_mismatch": period_mismatch,
        "warnings": warnings,
    }


if __name__ == "__main__":

    symbol = input("Enter company ticker: ").strip()

    company = fetch_company_financials(symbol)
    validation = validate_company_data(company)

    print("\nCOMPANY PROFILE")
    print("-" * 60)

    print("Name:", company["name"])
    print("Ticker:", company["ticker"])
    print("Sector:", company["sector"])
    print("Industry:", company["industry"])
    print("Currency:", company["currency"])

    print("\nFINANCIAL STATEMENTS")
    print("-" * 60)

    print(
        f"{'Field':<24}"
        f"{'Value (M)':>14}"
        f"{'Fiscal Date':>16}"
    )

    for field, value in company["values"].items():

        date = company["metadata"][field]["fiscal_date"]

        value_text = (
            f"{value:,.2f}"
            if value is not None
            else "MISSING"
        )

        print(
            f"{field:<24}"
            f"{value_text:>14}"
            f"{str(date):>16}"
        )

    print("\nVALIDATION")
    print("-" * 60)

    print("Complete:", validation["complete"])
    print("Period mismatch:", validation["period_mismatch"])

    if validation["warnings"]:
        for warning in validation["warnings"]:
            print("WARNING:", warning)
    else:
        print("No validation warnings.")
