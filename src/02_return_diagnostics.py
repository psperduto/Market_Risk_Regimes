"""
02 — Return Distribution and Volatility Diagnostics

Investigate stylized facts motivating financial
risk regime classification.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "spy_daily_returns.parquet"
OUTPUT = ROOT / "data" / "processed" / "spy_return_diagnostics.parquet"

df = pd.read_parquet(INPUT).sort_values("session_date").copy()

r = df["log_return"]

print("=" * 60)
print("SPY RETURN DISTRIBUTION AND VOLATILITY DIAGNOSTICS")
print("=" * 60)

print("\nDistribution statistics:")
print(f"Mean:             {r.mean():.4f}%")
print(f"Standard dev.:    {r.std():.4f}%")
print(f"Skewness:         {skew(r):.4f}")
print(f"Excess kurtosis:  {kurtosis(r):.4f}")

jb = jarque_bera(r)

print(f"\nJarque-Bera statistic: {jb.statistic:.4f}")
print(f"Jarque-Bera p-value:   {jb.pvalue:.6g}")

print("\nReturn autocorrelation:")
for lag in [1, 5, 10, 20]:
    print(f"Lag {lag:2d}: {r.autocorr(lag):.4f}")

print("\nSquared-return autocorrelation:")
squared = r ** 2

for lag in [1, 5, 10, 20]:
    print(f"Lag {lag:2d}: {squared.autocorr(lag):.4f}")

print("\nLjung-Box test — returns:")
print(acorr_ljungbox(r, lags=[5, 10, 20], return_df=True))

print("\nLjung-Box test — squared returns:")
print(acorr_ljungbox(squared, lags=[5, 10, 20], return_df=True))

# Historical volatility estimates
df["vol_21d"] = (
    r.rolling(21).std() * np.sqrt(252)
)

df["vol_63d"] = (
    r.rolling(63).std() * np.sqrt(252)
)

print("\nRolling annualized volatility (%):")
print(
    (df[["vol_21d", "vol_63d"]].describe() * 1)
    .round(3)
    .to_string()
)

df.to_parquet(OUTPUT, index=False)

print(f"\nSaved: {OUTPUT}")
