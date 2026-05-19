"""
tests/generate_benchmark.py
============================
11-product synthetic benchmark dataset.
Each product has one dominant characteristic to test a specific model path.

Columns: ds, y, product  (+exog cols for P10/P11)

Product  | Characteristic                                  | Target Model
---------|--------------------------------------------------|-------------
P1_SARIMA     | AR(1) + annual seasonality + trend          | SARIMA
P2_ARIMA      | Random walk + AR, zero seasonality          | ARIMA
P3_ETS        | Smooth exponential growth + clean seas      | ETS
P4_GARCH      | GARCH(1,1) volatility clustering            | ARIMA_GARCH
P5_Prophet    | Daily 4yr, weekly+annual dual cycle+trend   | Prophet
P6_IMD        | 42% zeros, sparse Poisson demand            | IMD
P7_XGBoost    | Non-linear chaotic, 1500 obs                | XGBoost/LightGBM
P8_AutoARIMA  | Short (45 obs), moderate AR                 | AutoARIMA
P9_LinearReg  | Pure linear trend, white noise residuals    | LinearRegression
P10_SARIMAX   | Seasonal + trend + 2 exogenous regressors   | SARIMAX
P11_ARIMAX    | AR + non-seasonal + 1 exogenous regressor   | ARIMAX
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 2024
OUT  = Path(__file__).parent / "sample_datasets"
OUT.mkdir(exist_ok=True)


def make_dates(n, freq="W", start="2018-01-07"):
    return pd.date_range(start=start, periods=n, freq=freq)


def build_dataset():
    rng    = np.random.default_rng(SEED)
    frames = []

    # ── P1: SARIMA ────────────────────────────────────────────────────────
    n = 156
    t = np.arange(n)
    ar = np.zeros(n); ar[0] = rng.normal()
    for i in range(1, n):
        ar[i] = 0.75 * ar[i-1] + rng.normal(0, 1)
    y = 200 + 0.8*t + 35*np.sin(2*np.pi*t/52) + ar
    frames.append(pd.DataFrame({"ds": make_dates(n), "y": y, "product": "P1_SARIMA"}))

    # ── P2: ARIMA ─────────────────────────────────────────────────────────
    n = 200
    rw = np.cumsum(rng.normal(0, 1, n))
    ar = np.zeros(n); ar[0] = rng.normal()
    for i in range(1, n):
        ar[i] = 0.65 * ar[i-1] + rng.normal(0, 0.8)
    y = 100 + rw + ar
    frames.append(pd.DataFrame({"ds": make_dates(n), "y": y, "product": "P2_ARIMA"}))

    # ── P3: ETS ───────────────────────────────────────────────────────────
    n = 156; t = np.arange(n)
    y = 100 * np.exp(0.005*t) + 20*np.sin(2*np.pi*t/52) + rng.normal(0, 1.5, n)
    frames.append(pd.DataFrame({"ds": make_dates(n), "y": y, "product": "P3_ETS"}))

    # ── P4: ARIMA_GARCH ───────────────────────────────────────────────────
    n = 800; omega, alpha, beta = 0.0005, 0.15, 0.80
    h = np.zeros(n); eps = np.zeros(n)
    h[0] = omega / (1 - alpha - beta)
    for i in range(1, n):
        h[i]   = omega + alpha*eps[i-1]**2 + beta*h[i-1]
        eps[i] = np.sqrt(max(h[i], 1e-8)) * rng.standard_normal()
    frames.append(pd.DataFrame({"ds": make_dates(n, freq="B"), "y": eps, "product": "P4_GARCH"}))

    # ── P5: Prophet ───────────────────────────────────────────────────────
    n = 4*365; t = np.arange(n)
    weekly = 12*np.sin(2*np.pi*t/7)
    annual = 30*np.sin(2*np.pi*t/365)
    y = 150 + 0.06*t + weekly + annual + rng.normal(0, 3, n)
    frames.append(pd.DataFrame({"ds": pd.date_range("2018-01-01", periods=n, freq="D"), "y": y, "product": "P5_Prophet"}))

    # ── P6: IMD ───────────────────────────────────────────────────────────
    n = 120
    demand = rng.poisson(1.2, n).astype(float)
    demand[rng.random(n) < 0.42] = 0.0
    frames.append(pd.DataFrame({"ds": make_dates(n), "y": demand, "product": "P6_IMD"}))

    # ── P7: XGBoost ───────────────────────────────────────────────────────
    n = 1500; x = np.zeros(n); x[0] = 0.5
    for i in range(1, n):
        x[i] = 0.6*np.sin(x[i-1]) + 0.3*x[i-1]**2*np.exp(-abs(x[i-1])) + rng.normal(0, 0.05)
    frames.append(pd.DataFrame({"ds": make_dates(n), "y": x*100+500, "product": "P7_XGBoost"}))

    # ── P8: AutoARIMA ─────────────────────────────────────────────────────
    n = 45; ar = np.zeros(n); ar[0] = rng.normal(10, 2)
    for i in range(1, n):
        ar[i] = 0.6*ar[i-1] + rng.normal(0, 3)
    frames.append(pd.DataFrame({"ds": make_dates(n), "y": 80+ar, "product": "P8_AutoARIMA"}))

    # ── P9: LinearRegression ──────────────────────────────────────────────
    n = 100; t = np.arange(n, dtype=float)
    # iid noise only - no AR structure to keep autocorr=False
    y = 50 + 2.5*t + rng.normal(0, 2.5, n)
    frames.append(pd.DataFrame({"ds": make_dates(n), "y": y, "product": "P9_LinearReg"}))

    # ── P10: SARIMAX ──────────────────────────────────────────────────────
    # Seasonal + trend + 2 exogenous regressors (promo + price)
    n = 200; t = np.arange(n)
    promo = rng.integers(0, 2, n).astype(float)
    price = 10 + rng.normal(0, 0.5, n)
    seas  = 25*np.sin(2*np.pi*t/52)
    ar    = np.zeros(n); ar[0] = rng.normal()
    for i in range(1, n):
        ar[i] = 0.6*ar[i-1] + rng.normal(0, 1)
    y = 300 + 0.5*t + seas - 8*price + 40*promo + ar
    frames.append(pd.DataFrame({
        "ds":      make_dates(n),
        "y":       y,
        "promo":   promo,
        "price":   price,
        "product": "P10_SARIMAX",
    }))

    # ── P11: ARIMAX ───────────────────────────────────────────────────────
    # AR structure + exogenous (temperature), NO seasonality
    n = 180; t = np.arange(n)
    temperature = 20 + 5*rng.standard_normal(n)
    ar = np.zeros(n); ar[0] = rng.normal()
    for i in range(1, n):
        ar[i] = 0.7*ar[i-1] + rng.normal(0, 0.8)
    rw = np.cumsum(rng.normal(0, 0.5, n))
    y  = 100 + rw + 3*temperature + ar
    frames.append(pd.DataFrame({
        "ds":          make_dates(n),
        "y":           y,
        "temperature": temperature,
        "product":     "P11_ARIMAX",
    }))

    # Combine — fill missing exog cols with NaN for products that don't have them
    df = pd.concat(frames, ignore_index=True)
    df["ds"] = pd.to_datetime(df["ds"]).dt.strftime("%Y-%m-%d")
    return df


if __name__ == "__main__":
    df   = build_dataset()
    path = str(OUT / "benchmark_9products.csv")
    df.to_csv(path, index=False)

    meta = {
        "P1_SARIMA":    ("W", [],                      "SARIMA"),
        "P2_ARIMA":     ("W", [],                      "ARIMA"),
        "P3_ETS":       ("W", [],                      "ETS"),
        "P4_GARCH":     ("B", [],                      "ARIMA_GARCH"),
        "P5_Prophet":   ("D", [],                      "Prophet"),
        "P6_IMD":       ("W", [],                      "IMD"),
        "P7_XGBoost":   ("W", [],                      "XGBoost/LightGBM"),
        "P8_AutoARIMA": ("W", [],                      "AutoARIMA"),
        "P9_LinearReg": ("W", [],                      "LinearRegression"),
        "P10_SARIMAX":  ("W", ["promo","price"],       "SARIMAX"),
        "P11_ARIMAX":   ("W", ["temperature"],         "ARIMAX"),
    }

    print(f"Benchmark dataset: {len(df)} rows | {df['product'].nunique()} products")
    print(f"Saved to: {path}\n")
    print(f"{'Product':<18} {'Rows':>5}  {'Freq'}  {'Exog':<20} {'Target Model'}")
    print("─" * 70)
    for prod, (freq, exog, model) in meta.items():
        n = len(df[df["product"] == prod])
        print(f"  {prod:<16} {n:>5}  {freq:<5}  {str(exog):<20} {model}")