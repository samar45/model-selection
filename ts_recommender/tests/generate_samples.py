"""
Generates synthetic CSV datasets covering all major time series archetypes.
Used by the test suite to validate the recommender produces sensible results.

Scenarios
---------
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
OUT  = Path(__file__).parent.parent / "sample_datasets"
OUT.mkdir(exist_ok=True)


def _dates(start: str, periods: int, freq: str) -> pd.DatetimeIndex:
    return pd.date_range(start=start, periods=periods, freq=freq)


def gen_monthly_seasonal(n=120) -> str:
    rng  = np.random.default_rng(SEED)
    t    = np.arange(n)
    seas = 20 * np.sin(2 * np.pi * t / 12)
    data = 100 + 0.5 * t + seas + rng.normal(0, 3, n)
    df   = pd.DataFrame({"date": _dates("2015-01-01", n, "MS"), "sales": data})
    path = str(OUT / "monthly_seasonal.csv")
    df.to_csv(path, index=False)
    return path


def gen_daily_trending(n=365) -> str:
    rng  = np.random.default_rng(SEED + 1)
    t    = np.arange(n)
    data = 15 + 0.01 * t + rng.normal(0, 2, n)
    df   = pd.DataFrame({"date": _dates("2023-01-01", n, "D"), "temperature": data})
    path = str(OUT / "daily_trending.csv")
    df.to_csv(path, index=False)
    return path


def gen_financial_garch(n=1000) -> str:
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
    rng   = np.random.default_rng(SEED + 3)
    t     = np.arange(n)
    promo = rng.integers(0, 2, n).astype(float)
    price = 10 + rng.normal(0, 0.5, n)
    seas  = 15 * np.sin(2 * np.pi * t / 12)
    demand = 200 + 0.3 * t + seas - 5 * price + 30 * promo + rng.normal(0, 5, n)
    df = pd.DataFrame({
        "date":   _dates("2013-01-01", n, "MS"),
        "demand": demand,
        "promo":  promo,
        "price":  price,
    })
    path = str(OUT / "multivariate_exog.csv")
    df.to_csv(path, index=False)
    return path


def gen_nonlinear_large(n=1200) -> str:
    rng = np.random.default_rng(SEED + 4)
    x   = np.zeros(n)
    x[0] = 0.5
    for t in range(1, n):
        x[t] = 0.7 * np.sin(x[t - 1]) + 0.2 * x[t - 1] ** 2 + rng.normal(0, 0.1)
    df   = pd.DataFrame({"date": _dates("2010-01-01", n, "D"), "value": x * 100 + 500})
    path = str(OUT / "nonlinear_large.csv")
    df.to_csv(path, index=False)
    return path


def gen_intermittent_demand(n=104) -> str:
    rng    = np.random.default_rng(SEED + 5)
    demand = rng.poisson(1.5, n).astype(float)
    demand[rng.random(n) < 0.45] = 0.0
    df   = pd.DataFrame({"date": _dates("2022-01-01", n, "W"), "units": demand})
    path = str(OUT / "intermittent_demand.csv")
    df.to_csv(path, index=False)
    return path


def gen_short_simple(n=48) -> str:
    rng  = np.random.default_rng(SEED + 6)
    t    = np.arange(n, dtype=float)
    data = 50 + 3 * t + rng.normal(0, 5, n)
    df   = pd.DataFrame({"date": _dates("2021-01-01", n, "MS"), "revenue": data})
    path = str(OUT / "short_simple.csv")
    df.to_csv(path, index=False)
    return path


def gen_multi_seasonal(n=730) -> str:
    rng    = np.random.default_rng(SEED + 7)
    t      = np.arange(n)
    weekly = 10 * np.sin(2 * np.pi * t / 7)
    annual = 25 * np.sin(2 * np.pi * t / 365)
    data   = 500 + 0.05 * t + weekly + annual + rng.normal(0, 5, n)
    df     = pd.DataFrame({"date": _dates("2021-01-01", n, "D"), "traffic": data})
    path   = str(OUT / "multi_seasonal.csv")
    df.to_csv(path, index=False)
    return path


ALL_SCENARIOS = {
    "monthly_seasonal":    gen_monthly_seasonal,
    "daily_trending":      gen_daily_trending,
    "financial_garch":     gen_financial_garch,
    "multivariate_exog":   gen_multivariate_exog,
    "nonlinear_large":     gen_nonlinear_large,
    "intermittent_demand": gen_intermittent_demand,
    "short_simple":        gen_short_simple,
    "multi_seasonal":      gen_multi_seasonal,
}
