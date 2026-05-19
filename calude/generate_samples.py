"""
tests/generate_samples.py
==========================
Generates synthetic CSV datasets covering all major time series archetypes.
These are used to validate the recommender produces sensible results.

Scenarios:
  1. monthly_seasonal      → SARIMA / ETS expected
  2. daily_trending        → ARIMA / AutoARIMA expected
  3. financial_garch       → ARIMA_GARCH expected
  4. multivariate_exog     → SARIMAX / VARMAX expected
  5. nonlinear_large       → XGBoost / LightGBM expected
  6. intermittent_demand   → IMD expected
  7. short_simple          → LinearRegression / AutoARIMA expected
  8. multi_seasonal        → Prophet expected
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
OUT  = Path(__file__).parent / "sample_datasets"
OUT.mkdir(exist_ok=True)


def _dates(start: str, periods: int, freq: str) -> pd.DatetimeIndex:
    return pd.date_range(start=start, periods=periods, freq=freq)


# ─────────────────────────────────────────────────────────────────────────────
def gen_monthly_seasonal(n=120) -> str:
    """Monthly sales with strong annual seasonality + linear trend."""
    rng  = np.random.default_rng(SEED)
    t    = np.arange(n)
    seas = 20 * np.sin(2 * np.pi * t / 12)
    data = 100 + 0.5 * t + seas + rng.normal(0, 3, n)
    df   = pd.DataFrame({"date": _dates("2015-01-01", n, "MS"), "sales": data})
    path = str(OUT / "monthly_seasonal.csv")
    df.to_csv(path, index=False)
    return path


def gen_daily_trending(n=365) -> str:
    """Daily temperature-like series with trend, weak seasonality."""
    rng  = np.random.default_rng(SEED + 1)
    t    = np.arange(n)
    data = 15 + 0.01 * t + rng.normal(0, 2, n)
    df   = pd.DataFrame({"date": _dates("2023-01-01", n, "D"), "temperature": data})
    path = str(OUT / "daily_trending.csv")
    df.to_csv(path, index=False)
    return path


def gen_financial_garch(n=1000) -> str:
    """Simulated returns with GARCH(1,1) volatility clustering."""
    rng = np.random.default_rng(SEED + 2)
    omega, alpha, beta = 0.0001, 0.1, 0.85
    h   = np.zeros(n)
    eps = np.zeros(n)
    h[0] = omega / (1 - alpha - beta)
    for t in range(1, n):
        h[t]   = omega + alpha * eps[t - 1] ** 2 + beta * h[t - 1]
        eps[t] = np.sqrt(h[t]) * rng.standard_normal()
    df   = pd.DataFrame({"date": _dates("2020-01-01", n, "B"), "returns": eps})
    path = str(OUT / "financial_garch.csv")
    df.to_csv(path, index=False)
    return path


def gen_multivariate_exog(n=150) -> str:
    """Monthly demand with seasonal pattern + 2 exogenous predictors."""
    rng  = np.random.default_rng(SEED + 3)
    t    = np.arange(n)
    promo = rng.integers(0, 2, n).astype(float)
    price = 10 + rng.normal(0, 0.5, n)
    seas  = 15 * np.sin(2 * np.pi * t / 12)
    demand = 200 + 0.3 * t + seas - 5 * price + 30 * promo + rng.normal(0, 5, n)
    df    = pd.DataFrame({
        "date":   _dates("2013-01-01", n, "MS"),
        "demand": demand,
        "promo":  promo,
        "price":  price,
    })
    path = str(OUT / "multivariate_exog.csv")
    df.to_csv(path, index=False)
    return path


def gen_nonlinear_large(n=2000) -> str:
    """Large non-linear series with complex lag structure."""
    rng  = np.random.default_rng(SEED + 4)
    x    = np.zeros(n)
    x[0] = rng.normal()
    for t in range(1, n):
        x[t] = 0.7 * np.sin(x[t - 1]) + 0.3 * x[t - 1] ** 2 * np.exp(-x[t - 1] ** 2) + rng.normal(0, 0.1)
    feature1 = rng.normal(0, 1, n)
    feature2 = np.cumsum(rng.normal(0, 0.01, n))
    df   = pd.DataFrame({
        "date":     _dates("2018-01-01", n, "D"),
        "value":    x,
        "feature1": feature1,
        "feature2": feature2,
    })
    path = str(OUT / "nonlinear_large.csv")
    df.to_csv(path, index=False)
    return path


def gen_intermittent_demand(n=100) -> str:
    """Sparse demand series with ~35% zeros."""
    rng    = np.random.default_rng(SEED + 5)
    demand = rng.poisson(1.5, n).astype(float)
    mask   = rng.random(n) < 0.35
    demand[mask] = 0.0
    df    = pd.DataFrame({"date": _dates("2020-01-01", n, "W"), "units": demand})
    path  = str(OUT / "intermittent_demand.csv")
    df.to_csv(path, index=False)
    return path


def gen_short_simple(n=40) -> str:
    """Short, linear trending series."""
    rng  = np.random.default_rng(SEED + 6)
    t    = np.arange(n)
    data = 50 + 1.2 * t + rng.normal(0, 2, n)
    df   = pd.DataFrame({"date": _dates("2022-01-01", n, "MS"), "revenue": data})
    path = str(OUT / "short_simple.csv")
    df.to_csv(path, index=False)
    return path


def gen_multi_seasonal(n=730) -> str:
    """Daily series with weekly + annual seasonality (Prophet territory)."""
    rng  = np.random.default_rng(SEED + 7)
    t    = np.arange(n)
    weekly  = 10 * np.sin(2 * np.pi * t / 7)
    annual  = 25 * np.sin(2 * np.pi * t / 365)
    trend   = 0.05 * t
    data    = 200 + trend + weekly + annual + rng.normal(0, 3, n)
    df      = pd.DataFrame({"date": _dates("2022-01-01", n, "D"), "traffic": data})
    path    = str(OUT / "multi_seasonal.csv")
    df.to_csv(path, index=False)
    return path


# ─────────────────────────────────────────────────────────────────────────────
ALL_SCENARIOS = {
    "monthly_seasonal":    (gen_monthly_seasonal,  "SARIMA / ETS"),
    "daily_trending":      (gen_daily_trending,    "ARIMA / AutoARIMA"),
    "financial_garch":     (gen_financial_garch,   "ARIMA_GARCH"),
    "multivariate_exog":   (gen_multivariate_exog, "SARIMAX / VARMAX"),
    "nonlinear_large":     (gen_nonlinear_large,   "XGBoost / LightGBM"),
    "intermittent_demand": (gen_intermittent_demand,"IMD"),
    "short_simple":        (gen_short_simple,      "AutoARIMA / LinearRegression"),
    "multi_seasonal":      (gen_multi_seasonal,    "Prophet"),
}


if __name__ == "__main__":
    print("Generating sample datasets...")
    for name, (fn, expected) in ALL_SCENARIOS.items():
        path = fn()
        print(f"  ✓ {name:<25} → {path}  [expected: {expected}]")
    print(f"\nAll datasets written to: {OUT}")
