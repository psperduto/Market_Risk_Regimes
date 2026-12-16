# Modeling Financial Regimes with Hidden Markov Models

**Preston Sperduto | M.S. Statistics & Data Science, Binghamton University**

## Overview

This project investigates latent volatility regimes in financial returns and their implications for downside risk. The research progresses from Gaussian hidden Markov models (HMMs) to heavy-tailed Student-t HMMs and Markov-switching GARCH (MSGARCH), combining statistical estimation, numerical optimization, sequential filtering, Monte Carlo simulation, and out-of-sample risk evaluation.

The objective is to characterize changing market conditions and quantify conditional financial risk, rather than predict the exact timing of regime transitions or develop a trading strategy.

## Key findings

- Gaussian and Student-t HMMs identify two persistent volatility environments, with high-state annualized volatility approximately three times that of the low state.
- All 15 Gaussian HMM initializations converged to approximately the same training log-likelihood (-2,665.31), indicating empirical stability across the tested initializations, not proof of a global optimum.
- In 21-trading-day Student-t HMM simulations, the probability of a cumulative loss exceeding 5% increased from 3.97% to 20.33% when initialized in the high-volatility regime.
- Both traditional HMMs failed conditional coverage tests at the 95% and 99% one-day VaR levels. The reported Student-t and skewed Student-t MSGARCH specifications were not rejected at either level.
- Corporate credit tail-risk differences were economically suggestive but not statistically established by the moving-block bootstrap.

## Data and experimental design

| Component | Specification |
| --- | --- |
| Asset | SPDR S&P 500 ETF Trust (SPY) |
| Sample | January 5, 2016 – November 20, 2026 |
| Daily return observations | 2,737 |
| Training period | 2016–2023 |
| Held-out period | 2024–2026 |
| Return definition | 100 × log(P_t / P_(t-1)) |

Full-sample returns exhibit negative skewness (-0.678), excess kurtosis (15.74), and persistent volatility clustering. These properties motivate heavy-tailed emissions and time-varying conditional volatility.

![Empirical return distribution, Q-Q plot, daily returns and rolling volatility](docs/figures/return-diagnostics.png)

## Statistical methodology

1. **Exploratory diagnostics:** empirical return distributions, normal Q-Q plots, rolling volatility, autocorrelation and Ljung–Box tests.
2. **Gaussian HMM:** two-state Markov chain with regime-specific means and variances, estimated using Baum–Welch expectation-maximization; forward-backward probabilities and multiple initializations.
3. **Student-t HMM:** state-specific location, scale and degrees of freedom, estimated by numerical maximum likelihood using a log-space forward likelihood and constrained parameter transformations.
4. **Parameter uncertainty:** parametric bootstrap with state labels ordered by variance; 300 replications for the Gaussian HMM.
5. **Conditional volatility:** GARCH and Markov-switching GARCH specifications to account for within-regime volatility dynamics.
6. **Risk simulation:** sample future latent states from the transition matrix and conditional returns from fitted emissions; aggregate log returns into cumulative simple returns.
7. **Validation:** chronological holdout, training-defined rolling-volatility benchmark, Kupiec unconditional coverage and Christoffersen independence and conditional coverage tests.

### Numerical estimation and regime identification

![Gaussian HMM convergence across 15 initializations](docs/figures/em-convergence.png)

Filtered probabilities use only observations available through the current trading day; smoothed probabilities use the full observed sequence and are used for historical interpretation rather than forward forecasting.

![Historical returns and smoothed Gaussian HMM regime probabilities](docs/figures/historical-regimes.png)

The 21-day rolling-volatility benchmark uses a threshold estimated from the training period. Gaussian HMM filtered classifications agreed with this proxy on 84.68% of the reported training comparisons. The benchmark is not an observed ground truth for latent states.

## Estimated regime characteristics

| Characteristic | Gaussian low | Gaussian high | Student-t low | Student-t high |
| --- | ---: | ---: | ---: | ---: |
| Mean daily return (%) | 0.1156 | -0.0828 | 0.1111 | -0.0107 |
| Annualized volatility (%) | 8.87 | 28.39 | 8.80 | 26.53 |
| State persistence (%) | 98.05 | 96.50 | 98.28 | 97.49 |
| Expected duration (trading days) | 51.2 | 28.5 | 58.0 | 39.8 |
| Degrees of freedom | — | — | 7.22 | 4.74 |

![Estimated Gaussian return distributions by regime](docs/figures/regime-distributions.png)

The simpler HMMs describe persistent volatility environments. With conditional volatility dynamics included, the reported Student-t and skewed Student-t MSGARCH models have second-state expected durations of 1.39 and 2.90 trading days, respectively. This suggests a different interpretation of latent states, representing shorter-lived shocks rather than necessarily the same regimes as the HMMs.

## Regime-conditioned Monte Carlo risk

The following estimates describe 21-trading-day cumulative returns conditional on the initial state of the fitted Student-t HMM. Subsequent regime transitions are allowed in each simulated path.

| Risk measure | Low-volatility start | High-volatility start |
| --- | ---: | ---: |
| 99% Value at Risk | 9.61% | 15.70% |
| 99% Expected Shortfall | 12.22% | 18.13% |
| Probability of loss exceeding 5% | 3.97% | 20.33% |
| Return standard deviation | 3.88% | 7.01% |

![Initial regime dependence of simulated downside risk across horizons](docs/figures/conditional-risk.png)

These are model-implied conditional scenarios, not guaranteed future outcomes.

## Out-of-sample risk backtesting

One-day-ahead VaR forecasts were evaluated on held-out observations from 2024–2026 at the 95% and 99% confidence levels. The table below reproduces the reported comparison from the formal research report.

![Out-of-sample VaR backtesting results](docs/figures/var-backtesting.png)

The traditional HMMs underestimated tail risk and failed the conditional coverage tests. The displayed MSGARCH alternatives were not rejected by those tests, suggesting that within-regime volatility dynamics are important for short-horizon risk estimation. Non-rejection does not establish that a model is correctly specified.

## Corporate credit and refinancing application

The extended research examines forward corporate credit-spread changes conditional on inferred equity volatility regimes. A moving-block bootstrap (2,000 replications, 42 trading-day blocks) was used to assess differences in upper-tail spread widening. At the 21-day horizon, the estimated high-minus-low regime difference in the 95th percentile was 8.60 basis points for investment-grade credit and 38.65 basis points for high-yield credit. Both confidence intervals included zero, as did the corresponding 5-day intervals.

The Streamlit dashboard and supporting Python modules translate regime estimates into financial stress scenarios and refinancing-cost sensitivity analysis. These scenarios are exploratory and should not be interpreted as validated forecasts of corporate borrowing costs.

## Repository structure

```text
market-risk-regimes/
├── src/                 # Data processing, HMMs, filtering, simulation, risk and credit modules
├── notebooks/           # Extended research notebook
├── dashboard/app.py     # Streamlit application
├── docs/figures/         # Selected original research figures
├── Final_Report.Rmd      # Formal report source
├── requirements.txt     # Python dependency file (not yet populated)
└── README.md
```

## Technologies and reproducibility

Python, NumPy, pandas, SciPy, Numba, statistical time-series tools, Streamlit, and R/R Markdown for supplementary research and reporting.

The numbered scripts in `src/` document the main Python research stages, starting with data preparation and progressing through model estimation, filtering, backtesting and regime analysis. The notebook contains extended analysis. This repository is currently a source-code and research-results release: the original datasets, saved model outputs and generated artifacts are excluded. Some scripts, the report source and the dashboard require these local inputs; a complete clean-environment installation and end-to-end reproduction have not yet been verified. The Python dependency file still needs to be populated.

## Limitations

- Results are based on one equity ETF and a restricted two-state specification.
- Latent states are inferred, not directly observed; rolling volatility is only a proxy.
- Historical conditional scenarios depend on model assumptions and estimated parameters.
- Corporate credit bootstrap results do not propagate HMM parameter uncertainty and are sensitive to limited tail observations.

