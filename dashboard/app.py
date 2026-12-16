
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# PROJECT IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.company_data import (
    fetch_company_financials,
    validate_company_data,
)

from src.company_financials import (
    CompanyFinancials,
    calculate_financial_metrics,
)

from src.regime_dashboard import (
    load_regime_history,
    latest_regime_summary,
    expected_regime_durations,
    stationary_distribution,
    TRANSITION_MATRIX,
)

from src.stress_testing import (
    StressAssumptions,
    run_corporate_stress_test,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Corporate Risk Terminal",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1450px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    h1, h2, h3 {
        letter-spacing: -0.035em;
        font-weight: 650 !important;
    }

    h1 {
        font-size: 2rem !important;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.20);
        border-radius: 6px;
        padding: 16px;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.85rem;
        font-weight: 500;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.6rem;
        font-weight: 650;
    }

    div[data-testid="stAlert"] {
        border-radius: 6px;
    }

    div[data-testid="stTabs"] button {
        font-weight: 550;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# CONFIGURATION
# ============================================================

FIELDS = {
    "total_debt": "Total Debt",
    "cash": "Cash & Equivalents",
    "ebitda": "EBITDA",
    "interest_expense": "Annual Interest Expense",
    "operating_cash_flow": "Operating Cash Flow",
    "capital_expenditures": "Capital Expenditures",
    "debt_due_12m": "Debt Due Within 12 Months",
}

DEFAULTS = {
    "total_debt": 1000.0,
    "cash": 150.0,
    "ebitda": 250.0,
    "interest_expense": 60.0,
    "operating_cash_flow": 190.0,
    "capital_expenditures": 70.0,
    "debt_due_12m": 300.0,
}


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def get_regime_data():
    return load_regime_history()


def load_company(symbol):
    company = fetch_company_financials(symbol)
    validation = validate_company_data(company)
    return company, validation


# ============================================================
# FORMATTING
# ============================================================

def format_multiple(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:,.2f}x"


def format_money(value):
    if value is None or pd.isna(value):
        return "N/A"

    if abs(value) >= 1000:
        return f"{value / 1000:,.2f}B"

    return f"{value:,.2f}M"


def format_pct(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:.2f}%"


def valid_metric(required_fields):
    return not bool(
        set(required_fields) & st.session_state.missing_fields
    )


# ============================================================
# SESSION STATE
# ============================================================

for field, value in DEFAULTS.items():
    if field not in st.session_state:
        st.session_state[field] = value

STATE_DEFAULTS = {
    "company_name": "Example Corporation",
    "company_ticker": "",
    "company_currency": "USD",
    "loaded_company": None,
    "validation": None,
    "lookup_error": None,
    "missing_fields": set(),
    "edited_fields": set(),
}

for key, value in STATE_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def mark_edited(field):
    st.session_state.edited_fields.add(field)
    st.session_state.missing_fields.discard(field)


# ============================================================
# CURRENT COMPANY
# ============================================================

def current_company():
    return CompanyFinancials(
        name=st.session_state.company_name,
        ticker=st.session_state.company_ticker,
        total_debt=st.session_state.total_debt,
        cash=st.session_state.cash,
        ebitda=st.session_state.ebitda,
        interest_expense=st.session_state.interest_expense,
        operating_cash_flow=st.session_state.operating_cash_flow,
        capital_expenditures=st.session_state.capital_expenditures,
        debt_due_12m=st.session_state.debt_due_12m,
        currency=st.session_state.company_currency,
        units="millions",
    )


# ============================================================
# HEADER AND COMPANY LOOKUP
# ============================================================

header_left, header_right = st.columns([2, 3])

with header_left:
    st.title("Corporate Risk Terminal")

with header_right:
    with st.form("ticker_lookup"):
        ticker_col, button_col = st.columns([4, 1])

        with ticker_col:
            ticker_input = st.text_input(
                "Ticker",
                placeholder="Search company ticker: MSFT, F, AAPL",
                label_visibility="collapsed",
            )

        with button_col:
            lookup = st.form_submit_button(
                "Load",
                use_container_width=True,
            )


if lookup:
    try:
        company_data, validation = load_company(
            ticker_input.strip().upper()
        )

        st.session_state.loaded_company = company_data
        st.session_state.validation = validation
        st.session_state.lookup_error = None

        st.session_state.company_name = company_data["name"]
        st.session_state.company_ticker = company_data["ticker"]
        st.session_state.company_currency = company_data["currency"]

        missing = set()

        for field in FIELDS:
            value = company_data["values"].get(field)

            if value is None:
                missing.add(field)
                st.session_state[field] = 0.0
            else:
                st.session_state[field] = float(value)

        st.session_state.missing_fields = missing
        st.session_state.edited_fields = set()

    except Exception as exc:
        st.session_state.lookup_error = str(exc)


if st.session_state.lookup_error:
    st.error(st.session_state.lookup_error)


company = current_company()
metrics = calculate_financial_metrics(company)

regime_history = get_regime_data()
latest_regime = latest_regime_summary(regime_history)


# ============================================================
# STRESS ASSUMPTIONS
# ============================================================

def build_stress_assumptions(
    credit_category="High Yield",
    regime=None,
    horizon=21,
    treasury_yield=4.30,
    existing_rate=5.0,
    firm_premium=0.0,
    treasury_change=0.0,
    cash_fraction=50,
    fcf_fraction=50,
    ebitda_decline=10.0,
    minimum_coverage=2.0,
):
    return StressAssumptions(
        credit_category=credit_category,
        regime=regime or latest_regime["regime"],
        horizon=horizon,
        treasury_yield_pct=treasury_yield,
        existing_maturing_debt_rate_pct=existing_rate,
        firm_premium_pct=firm_premium,
        treasury_change_bps=treasury_change,
        available_cash_fraction=cash_fraction / 100,
        available_fcf_fraction=fcf_fraction / 100,
        ebitda_decline_pct=ebitda_decline,
        minimum_interest_coverage=minimum_coverage,
    )


# ============================================================
# NAVIGATION
# ============================================================

tab_overview, tab_financials, tab_regimes, tab_stress = st.tabs(
    [
        "Overview",
        "Financials",
        "Market Regimes",
        "Stress Testing",
    ]
)


# ============================================================
# OVERVIEW
# ============================================================

with tab_overview:

    st.subheader(st.session_state.company_name)

    st.write(
        f"{st.session_state.company_ticker or 'Manual'}"
        f"  |  {st.session_state.company_currency}"
    )

    if st.session_state.missing_fields:
        st.warning(
            "Some financial inputs are missing. Complete them "
            "in Financials before interpreting the affected metrics."
        )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Debt / EBITDA",
        format_multiple(metrics["debt_to_ebitda"])
        if valid_metric(["total_debt", "ebitda"])
        else "N/A",
    )

    col2.metric(
        "Net Debt / EBITDA",
        format_multiple(metrics["net_debt_to_ebitda"])
        if valid_metric(["total_debt", "cash", "ebitda"])
        else "N/A",
    )

    col3.metric(
        "Interest Coverage",
        format_multiple(metrics["interest_coverage"])
        if valid_metric(["ebitda", "interest_expense"])
        else "N/A",
    )

    col4.metric(
        "Liquidity Coverage",
        format_multiple(metrics["liquidity_coverage"])
        if valid_metric([
            "cash",
            "operating_cash_flow",
            "capital_expenditures",
            "debt_due_12m",
        ])
        else "N/A",
    )

    col5, col6, col7, col8 = st.columns(4)

    col5.metric(
        "Total Debt",
        format_money(metrics["total_debt"])
        if valid_metric(["total_debt"])
        else "N/A",
    )

    col6.metric(
        "Net Debt",
        format_money(metrics["net_debt"])
        if valid_metric(["total_debt", "cash"])
        else "N/A",
    )

    col7.metric(
        "Free Cash Flow",
        format_money(metrics["free_cash_flow"])
        if valid_metric([
            "operating_cash_flow",
            "capital_expenditures",
        ])
        else "N/A",
    )

    col8.metric(
        "12-Month Debt Maturity",
        format_money(company.debt_due_12m)
        if valid_metric(["debt_due_12m"])
        else "N/A",
    )

    st.divider()

    # --------------------------------------------------------
    # MARKET ENVIRONMENT
    # --------------------------------------------------------

    st.subheader("Market Environment")

    market_col1, market_col2, market_col3 = st.columns(3)

    market_col1.metric(
        "SPY Market Regime",
        latest_regime["regime"],
    )

    market_col2.metric(
        "High-Volatility Probability",
        f"{latest_regime['p_high']:.2%}",
    )

    market_col3.metric(
        "HMM Observation",
        latest_regime["date"].strftime("%Y-%m-%d"),
    )

    st.divider()

    # --------------------------------------------------------
    # FINANCIAL RISK FACTORS
    # --------------------------------------------------------

    st.subheader("Financial Risk Factors")

    risk_factors = []

    leverage = metrics["debt_to_ebitda"]
    coverage = metrics["interest_coverage"]
    liquidity = metrics["liquidity_coverage"]
    maturity = metrics["maturity_concentration"]

    if valid_metric(["total_debt", "ebitda"]):
        if leverage is not None and leverage > 4:
            risk_factors.append(
                ("Leverage", "Elevated", f"{leverage:.2f}x")
            )

    if valid_metric(["ebitda", "interest_expense"]):
        if coverage is not None and coverage < 2:
            risk_factors.append(
                ("Interest Coverage", "Elevated", f"{coverage:.2f}x")
            )

    if valid_metric([
        "cash",
        "operating_cash_flow",
        "capital_expenditures",
        "debt_due_12m",
    ]):
        if liquidity is not None and liquidity < 1:
            risk_factors.append(
                ("Liquidity Coverage", "Watch", f"{liquidity:.2f}x")
            )

    if valid_metric(["total_debt", "debt_due_12m"]):
        if maturity is not None and maturity > 0.30:
            risk_factors.append(
                (
                    "Near-Term Debt Concentration",
                    "Watch",
                    f"{maturity:.1%}",
                )
            )

    if risk_factors:
        st.dataframe(
            pd.DataFrame(
                risk_factors,
                columns=["Risk Factor", "Flag", "Value"],
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.write("No screening thresholds triggered.")

    if st.session_state.validation:
        for warning in st.session_state.validation["warnings"]:
            st.warning(warning)


# ============================================================
# FINANCIALS
# ============================================================

with tab_financials:

    st.subheader("Company Financials")

    company_col1, company_col2, company_col3 = st.columns(3)

    with company_col1:
        st.text_input("Company Name", key="company_name")

    with company_col2:
        st.text_input("Ticker", key="company_ticker")

    with company_col3:
        st.text_input(
            "Reporting Currency",
            key="company_currency",
        )

    st.divider()

    st.write("Financial Statement Values (Millions)")

    left_inputs, right_inputs = st.columns(2)

    for index, (field, label) in enumerate(FIELDS.items()):

        target = (
            left_inputs if index % 2 == 0 else right_inputs
        )

        with target:
            st.number_input(
                label,
                key=field,
                step=10.0,
                format="%.2f",
                on_change=mark_edited,
                args=(field,),
            )

            if field in st.session_state.missing_fields:
                st.caption("Not available from source")

    if st.session_state.loaded_company:

        st.divider()
        st.subheader("Financial Statement Sources")

        source_rows = []

        for field, label in FIELDS.items():

            metadata = (
                st.session_state.loaded_company["metadata"]
                .get(field, {})
            )

            source_rows.append({
                "Financial Item": label,
                "Fiscal Date": metadata.get("fiscal_date"),
                "Source": metadata.get("source_row"),
                "Edited": field in st.session_state.edited_fields,
            })

        st.dataframe(
            pd.DataFrame(source_rows),
            hide_index=True,
            use_container_width=True,
        )


# ============================================================
# MARKET REGIMES
# ============================================================

with tab_regimes:

    durations = expected_regime_durations()
    stationary = stationary_distribution()

    st.subheader("SPY Student-t HMM")

    st.write(
        f"Latest observation: "
        f"{latest_regime['date']:%B %d, %Y}"
    )

    r1, r2, r3, r4 = st.columns(4)

    r1.metric(
        "Current Regime",
        latest_regime["regime"],
    )

    r2.metric(
        "High-Volatility Probability",
        f"{latest_regime['p_high']:.2%}",
    )

    r3.metric(
        "Low-State Duration",
        f"{durations['Low Volatility']:.1f} sessions",
    )

    r4.metric(
        "High-State Duration",
        f"{durations['High Volatility']:.1f} sessions",
    )

    st.divider()

    # --------------------------------------------------------
    # FILTERED REGIME PROBABILITY WITH TIME-WINDOW SLIDER
    # --------------------------------------------------------

    st.subheader("Filtered High-Volatility Probability")

    total_sessions = len(regime_history)

    window_size = st.slider(
        "Historical Window (Trading Sessions)",
        min_value=5,
        max_value=total_sessions,
        value=min(252, total_sessions),
        step=1,
        key="regime_window",
    )

    # Right edge always remains at the latest HMM observation.
    plot_history = regime_history.tail(window_size)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=plot_history["session_date"],
            y=plot_history["t_p_high_filtered"],
            mode="lines",
            name="High Volatility",
            line=dict(
                color="#C94F4F",
                width=1.5,
            ),
            fill="tozeroy",
            fillcolor="rgba(201,79,79,0.10)",
        )
    )

    fig.update_layout(
        height=390,
        margin=dict(l=10, r=10, t=15, b=10),
        yaxis=dict(
            title="Probability",
            range=[0, 1],
            tickformat=".0%",
        ),
        xaxis=dict(
            title="",
            range=[
                plot_history["session_date"].iloc[0],
                plot_history["session_date"].iloc[-1],
            ],
            rangeslider=dict(visible=False),
        ),
        showlegend=False,
        hovermode="x unified",
        template="plotly_white",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.subheader("Transition Probabilities")

    transition_df = pd.DataFrame(
        TRANSITION_MATRIX,
        index=["Low Volatility", "High Volatility"],
        columns=["Low Volatility", "High Volatility"],
    )

    st.dataframe(
        transition_df.style.format("{:.2%}"),
        use_container_width=True,
    )

    st.subheader("Regime Persistence")

    stationary_df = pd.DataFrame({
        "Regime": list(stationary.keys()),
        "Long-Run Probability": list(stationary.values()),
        "Expected Duration": [
            durations[regime]
            for regime in stationary.keys()
        ],
    })

    st.dataframe(
        stationary_df.style.format({
            "Long-Run Probability": "{:.2%}",
            "Expected Duration": "{:.1f} sessions",
        }),
        hide_index=True,
        use_container_width=True,
    )


# ============================================================
# STRESS TESTING
# ============================================================

with tab_stress:

    st.subheader("Corporate Refinancing Stress Test")

    input_col1, input_col2, input_col3 = st.columns(3)

    with input_col1:

        credit_category = st.selectbox(
            "Credit Category",
            ["Investment Grade", "High Yield"],
            index=1,
        )

        regime = st.selectbox(
            "Market Regime",
            ["Low Volatility", "High Volatility"],
            index=(
                1 if latest_regime["regime"] == "High Volatility"
                else 0
            ),
        )

        horizon = st.selectbox(
            "Stress Horizon",
            [5, 21],
            index=1,
            format_func=lambda x: f"{x} trading sessions",
        )

    with input_col2:

        treasury_yield = st.number_input(
            "Treasury Yield (%)",
            min_value=0.0,
            value=4.30,
            step=0.10,
        )

        existing_rate = st.number_input(
            "Existing Maturing Debt Rate (%)",
            min_value=0.0,
            value=5.0,
            step=0.25,
        )

        firm_premium = st.number_input(
            "Additional Firm Credit Premium (%)",
            value=0.0,
            step=0.25,
        )

    with input_col3:

        ebitda_decline = st.number_input(
            "EBITDA Decline (%)",
            min_value=0.0,
            max_value=100.0,
            value=10.0,
            step=5.0,
        )

        minimum_coverage = st.number_input(
            "Minimum Interest Coverage",
            min_value=0.1,
            value=2.0,
            step=0.25,
        )

        treasury_change = st.number_input(
            "Treasury Rate Shock (bps)",
            value=0.0,
            step=25.0,
        )

    st.divider()

    funding_col1, funding_col2 = st.columns(2)

    with funding_col1:
        cash_fraction = st.slider(
            "Cash Available for Debt Repayment",
            min_value=0,
            max_value=100,
            value=50,
            step=5,
            format="%d%%",
        )

    with funding_col2:
        fcf_fraction = st.slider(
            "Free Cash Flow Available for Debt Repayment",
            min_value=0,
            max_value=100,
            value=50,
            step=5,
            format="%d%%",
        )

    assumptions = build_stress_assumptions(
        credit_category=credit_category,
        regime=regime,
        horizon=horizon,
        treasury_yield=treasury_yield,
        existing_rate=existing_rate,
        firm_premium=firm_premium,
        treasury_change=treasury_change,
        cash_fraction=cash_fraction,
        fcf_fraction=fcf_fraction,
        ebitda_decline=ebitda_decline,
        minimum_coverage=minimum_coverage,
    )

    if st.session_state.missing_fields:

        st.warning(
            "Complete the missing financial inputs in "
            "Financials before running the stress test."
        )

    else:

        try:
            stress = run_corporate_stress_test(
                company,
                assumptions,
            )

        except (ValueError, FileNotFoundError, IndexError) as exc:
            st.error(str(exc))

        else:

            scenarios = stress["scenarios"]

            baseline = scenarios.loc[
                scenarios["scenario"] == "Baseline"
            ].iloc[0]

            severe = scenarios.loc[
                scenarios["scenario"] == "99th Percentile"
            ].iloc[0]

            st.subheader("Refinancing Exposure")

            m1, m2, m3, m4 = st.columns(4)

            m1.metric(
                "Debt Maturing",
                format_money(stress["debt_due_12m"]),
            )

            m2.metric(
                "Internal Debt Repayment",
                format_money(stress["debt_repaid_internally"]),
            )

            m3.metric(
                "External Refinancing Need",
                format_money(stress["refinancing_need"]),
            )

            m4.metric(
                "Critical Borrowing Rate",
                format_pct(stress["critical_rate_pct"]),
            )

            st.divider()

            st.subheader("Market Stress Scenarios")

            display = scenarios[
                [
                    "scenario",
                    "spread_change_bps",
                    "borrowing_rate_pct",
                    "total_annual_interest",
                    "interest_coverage",
                    "coverage_breach",
                ]
            ].copy()

            display.columns = [
                "Scenario",
                "Spread Change (bps)",
                "Borrowing Rate (%)",
                "Annual Interest (M)",
                "Interest Coverage",
                "Coverage Breach",
            ]

            st.dataframe(
                display.style.format({
                    "Spread Change (bps)": "{:+.2f}",
                    "Borrowing Rate (%)": "{:.2f}%",
                    "Annual Interest (M)": "{:,.2f}",
                    "Interest Coverage": "{:.2f}x",
                }),
                hide_index=True,
                use_container_width=True,
            )

            st.divider()

            st.subheader("Interest Coverage Under Stress")

            fig_stress = go.Figure()

            fig_stress.add_trace(
                go.Bar(
                    x=scenarios["scenario"],
                    y=scenarios["interest_coverage"],
                    marker_color="#3C78A8",
                    name="Interest Coverage",
                )
            )

            fig_stress.add_hline(
                y=minimum_coverage,
                line_dash="dash",
                line_color="#C94F4F",
                annotation_text="Minimum Coverage",
            )

            fig_stress.update_layout(
                height=380,
                template="plotly_white",
                margin=dict(l=10, r=10, t=15, b=10),
                yaxis_title="EBITDA / Interest Expense",
                xaxis_title="",
                showlegend=False,
            )

            st.plotly_chart(
                fig_stress,
                use_container_width=True,
            )

            st.divider()

            st.subheader("Risk Assessment")

            if stress["refinancing_need"] <= 0:

                st.success(
                    "Modeled available resources cover the "
                    "near-term debt maturity. No external "
                    "refinancing is required under these assumptions."
                )

            else:

                st.write(
                    f"Estimated external refinancing requirement: "
                    f"**{format_money(stress['refinancing_need'])}**"
                )

                if bool(severe["coverage_breach"]):

                    st.error(
                        f"The 99th-percentile spread scenario "
                        f"reduces interest coverage to "
                        f"{severe['interest_coverage']:.2f}x, "
                        f"below the selected "
                        f"{minimum_coverage:.2f}x threshold."
                    )

                else:

                    st.success(
                        f"Interest coverage remains above "
                        f"{minimum_coverage:.2f}x under the "
                        f"historical 99th-percentile spread scenario."
                    )

                st.write(
                    f"Baseline coverage: "
                    f"**{baseline['interest_coverage']:.2f}x**"
                    f"  |  "
                    f"99th-percentile coverage: "
                    f"**{severe['interest_coverage']:.2f}x**"
                )

                interest_increase = (
                    severe["total_annual_interest"]
                    - baseline["total_annual_interest"]
                )

                st.write(
                    f"Additional annual interest relative "
                    f"to baseline: "
                    f"**{format_money(interest_increase)}**"
                )

                critical = stress["critical_rate_pct"]

                if critical is not None:

                    baseline_rate = baseline["borrowing_rate_pct"]

                    headroom_bps = (
                        critical - baseline_rate
                    ) * 100

                    st.write(
                        f"Borrowing-rate headroom before the "
                        f"selected coverage threshold: "
                        f"**{headroom_bps:,.0f} bps**"
                    )

            st.caption(
                f"Historical credit-spread sample: "
                f"{stress['market_scenarios']['observations']} "
                f"observations in the selected SPY volatility regime. "
                f"Scenarios are sensitivities, not calibrated "
                f"default probabilities or forecasts."
            )
