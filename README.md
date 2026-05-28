# Time Series Model Recommender

A tool that analyses any time series dataset and tells you:
1. **What the data looks like** — statistical characteristics (trend, seasonality, volatility, etc.)
2. **Which forecasting model to use** — ranked recommendations from 14 models (ARIMA, Prophet, XGBoost, LSTM, etc.)

---

## Quick Start

### 1. Install dependencies

```bash
cd ts_recommender
pip install -r requirements.txt
```

### 2. Run on your own data

```bash
# Statistical analysis only (what is this data?)
python main.py --analyze --file your_data.csv --target your_column

# Full pipeline (analysis + which model to use)
python main.py --file your_data.csv --target your_column
```

That's it. The tool auto-detects your date column, frequency, and exogenous variables.

---

## What You Get

### Statistical Analysis Report (`--analyze`)

```
╔══════════════════════════════════════════════════════════════════╗
║                    TIME SERIES ANALYSIS REPORT                   ║
╚══════════════════════════════════════════════════════════════════╝

  ── DATA PROFILE ──────────────────────────────────────────────────
  Observations   : 120
  Date range     : 2015-01-01 → 2024-12-01
  Frequency      : Monthly (M)
  Target         : sales
  Missing values : None
  Outliers       : 2 detected (IQR method)

  ── STATISTICAL FINGERPRINT ───────────────────────────────────────
  ✓ Stationarity   Stationary           [ADF p=<0.001 | KPSS p=0.100]
  ✓ Trend          Upward (str=0.53)    [Mann-Kendall z=8.64, p=<0.001]
  ✓ Seasonality    Period=12, str=0.98  [STL=0.98 | FFT ✓ | ACF ✓]
  ✗ Multi-seasonal
  ✓ Autocorrelated                      [Ljung-Box Q=185.4, p=<0.001]
  ✗ ARCH effects                        [ARCH-LM p=0.999]
  ✗ Non-linear    (Linear)             [F-test p=0.21]
  ✗ Intermittent  (0.0% zeros)

  ── MODELING HINTS ────────────────────────────────────────────────
  AR order p         : 1   (PACF cutoff)
  MA order q         : 1   (ACF cutoff)
  Needs differencing : No
  Seasonal period s  : 12

  ── TEST DETAILS ──────────────────────────────────────────────────
  ADF          : t=-7.985, p=<0.001   → Stationary
  KPSS         : stat=0.015, p=0.100  → Stationary
  Mann-Kendall : z=8.644, p=<0.001    → Significant upward trend
  Ljung-Box    : Q=185.4, p=<0.001    → Autocorrelated
  ARCH-LM      : LM=0.71, p=0.999     → No ARCH effects
  Jarque-Bera  : stat=426.2, p=<0.001 → Non-normal residuals
  Linearity F  : F=74.15, p=<0.001    → Non-linear
  Intermittency: 0.0% zeros           → Non-intermittent
```

### Model Recommendation Report (no `--analyze`)

Runs the analysis above, then adds:

```
╔══════════════════════════════════════════════════════════════════╗
║                      MODEL SELECTION REPORT                      ║
╚══════════════════════════════════════════════════════════════════╝

  ── TOP 3 RECOMMENDED MODELS ──────────────────────────────────────

  🥇  [1] SARIMA  |  Score: 70  |  Confidence: HIGH
       Seasonal ARIMA — handles autocorrelation + a single seasonal period
         ✓ Required: autocorrelated
         ✓ Required: seasonal
         + Prefers: stationary

  🥈  [2] ARIMA   |  Score: 50  |  Confidence: MEDIUM
  🥉  [3] AutoARIMA | Score: 45 |  Confidence: MEDIUM

  ── CONFIGURATION HINTS — SARIMA ──────────────────────────────────
  Suggested AR order (p) : 1
  Suggested MA order (q) : 1
  Needs differencing     : No
  Seasonal period (s)    : 12
```

---

## All Commands

```bash
# Statistical analysis only — no model recommendation
python main.py --analyze --file data.csv --target sales

# Full pipeline — analysis + model recommendation
python main.py --file data.csv --target sales

# Specify extra options
python main.py --file data.csv --target sales --datetime date --freq M --top 5

# Provide exogenous columns (e.g. promotions, price)
python main.py --file data.csv --target sales --exog promo,price

# Save report to JSON
python main.py --file data.csv --target sales --json report.json

# Run demo on 8 built-in scenarios
python main.py --demo

# Run test suite (verify the tool is working correctly)
python main.py --test
```

---

## Options Reference

| Option | Description | Example |
|--------|-------------|---------|
| `--file` | Path to your CSV or Excel file | `--file sales.csv` |
| `--target` | Column to forecast (auto-detected if omitted) | `--target sales` |
| `--datetime` | Date column name (auto-detected if omitted) | `--datetime date` |
| `--freq` | Frequency override | `--freq M` |
| `--exog` | Exogenous (driver) columns, comma-separated | `--exog promo,price` |
| `--top` | Number of models to show (default: 3) | `--top 5` |
| `--json` | Save report to a JSON file | `--json out.json` |
| `--analyze` | Run statistical analysis only, skip model selection | |
| `--verbose` | Show detailed debug logs | |

### Frequency codes

| Code | Meaning |
|------|---------|
| `D` | Daily |
| `W` | Weekly |
| `M` | Monthly |
| `Q` | Quarterly |
| `Y` | Annual |
| `H` | Hourly |
| `B` | Business daily |

---

## Input Data Format

Your CSV just needs a **date column** and a **numeric target column**. Everything else is auto-detected.

```
date,sales
2020-01-01,1200
2020-02-01,1350
2020-03-01,980
...
```

- Date column name can be anything (`date`, `ds`, `timestamp`, `period`, etc.)
- Target column name can be anything
- Extra numeric columns are treated as **exogenous variables** automatically
- Works with `.csv` and `.xlsx` / `.xls` files

---

## Supported Models

| Model | Best for |
|-------|----------|
| ARIMA | Autocorrelated, non-seasonal univariate series |
| AutoARIMA | Same as ARIMA but order selected automatically |
| SARIMA | Seasonal + autocorrelated series |
| ARIMAX | ARIMA + known external drivers |
| SARIMAX | Seasonal ARIMA + external drivers |
| VARMAX | Multiple target series with external drivers |
| ETS | Smooth series with clear trend or seasonality |
| Prophet | Multi-seasonal series, daily data with weekly/yearly cycles |
| ARIMA-GARCH | Financial returns with volatility clustering |
| XGBoost | Non-linear series with lots of data (1000+ obs) |
| LightGBM | Same as XGBoost, faster on large datasets |
| RandomForest | Non-linear, stable but less accurate than boosting |
| LinearRegression | Short, clean linear series |
| IMD (Croston/SBA) | Intermittent demand (many zeros) |
| LSTM | Very long non-linear series (2000+ obs) |

---

## Statistical Tests Explained

The tool runs these tests automatically and interprets the results:

| Test | What it checks |
|------|----------------|
| **ADF** | Is the series stationary (stable mean/variance)? |
| **KPSS** | Confirms ADF result from the opposite direction |
| **Mann-Kendall** | Is there a consistent upward or downward trend? |
| **Ljung-Box** | Does the series have autocorrelation (memory)? |
| **ARCH-LM** | Is there volatility clustering (GARCH effects)? |
| **Jarque-Bera** | Are the residuals normally distributed? |
| **Linearity F-test** | Is the relationship with time linear or non-linear? |
| **Intermittency** | What fraction of values are zero? |
| **STL + FFT + ACF** | Is there seasonality, and what is the period? |

---

## Project Structure

```
ts_recommender/
├── ingestion/          ← loads CSV/Excel, detects columns + frequency
├── analysis/           ← runs all statistical tests → AnalysisReport
├── selection/          ← scores models using declarative rules → recommendations
├── tests/              ← synthetic test scenarios + test suite
├── sample_datasets/    ← built-in example datasets
├── main.py             ← CLI entry point
└── config.py           ← all thresholds and scoring weights
```

---

## Verify Everything Works

```bash
python main.py --test
```

Expected output:
```
══════════════════════════════════════════════════════════════
  TIME SERIES RECOMMENDER — TEST SUITE
══════════════════════════════════════════════════════════════
  ...
  Unit tests: 18 passed, 0 failed
  ...
  ALL TESTS PASSED ✓
══════════════════════════════════════════════════════════════
```
