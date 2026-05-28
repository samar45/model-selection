# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A **Time Series Model Recommender** split into two clean parts:

- **Part 1 — Statistical Analysis**: loads raw data, runs 8+ statistical tests, and returns a typed `AnalysisReport` with a rich console report
- **Part 2 — Model Selection**: takes the `AnalysisReport` and scores 14 candidate models (ARIMA, SARIMA, Prophet, LSTM, XGBoost, etc.) using declarative rules

## Running the Recommender

All commands are run from inside `ts_recommender/`:

```bash
# Part 1 only — statistical analysis + rich report
python main.py --analyze --file data.csv --target sales

# Part 1 + 2 — analysis + model recommendations
python main.py --file data.csv --target sales --top 3

# Run demo on all 8 built-in synthetic scenarios
python main.py --demo

# Run the full test suite (18 unit + 8 end-to-end)
python main.py --test

# Run 9-product benchmark test
python main.py --test-benchmark

# Save JSON report
python main.py --file data.csv --target sales --json report.json
```

## Package Structure

```
ts_recommender/
├── __init__.py               # public API: Analyzer, Recommender, AnalysisReport
├── config.py                 # ALL thresholds, scoring weights, complexity values
├── ingestion/
│   └── data_loader.py        # DataLoader → ParsedData
├── analysis/                 # PART 1 — standalone
│   ├── statistical_tests.py  # ADF, KPSS, Ljung-Box, ARCH-LM, MK, JB, linearity, intermittency
│   ├── seasonal_detector.py  # STL, FFT, ACF majority-vote seasonality
│   ├── fingerprint.py        # Analyzer class — orchestrates all tests → AnalysisReport
│   └── report.py             # AnalysisReport dataclass + print_report()
├── selection/                # PART 2 — takes AnalysisReport as input
│   ├── model_registry.py     # Declarative rules per model
│   ├── scorer.py             # Scores models against fingerprint dict
│   └── recommender.py        # Recommender + RecommendationResult
├── tests/
│   ├── generate_samples.py   # 8 synthetic scenarios for e2e tests
│   ├── generate_benchmark.py # 11-product engineered benchmark dataset
│   ├── test_suite.py         # 18 unit tests + 8 e2e integration tests
│   └── test_benchmark.py     # 19 benchmark tests (9 products × fingerprint + model)
├── main.py                   # CLI entry point (sys.path bootstrap here only)
├── formatter.py              # JSON serialisation for RecommendationResult
├── diagnostics.py            # Thin wrapper: standalone Part 1 runner
├── runner.py                 # Quick benchmark runner script
└── requirements.txt
```

## Two-Part Pipeline

```
Raw CSV / DataFrame
        ↓
  [ingestion] DataLoader → ParsedData
        ↓
  [analysis]  Analyzer.analyze() → AnalysisReport     ← Part 1 output
        ↓
  [selection] score_all_models(report.to_dict()) → ranked list
        ↓
  RecommendationResult (analysis_report + ranked_models)
```

**Key interface**: `AnalysisReport.to_dict()` is the only bridge between Part 1 and Part 2. The scorer never runs statistical tests; the `Analyzer` never knows about models.

## Key Files

| File | Role |
|---|---|
| `config.py` | All thresholds and weights — change constants here only |
| `analysis/report.py` | `AnalysisReport` dataclass — the typed Part 1 output |
| `analysis/fingerprint.py` | `Analyzer` — orchestrates all statistical tests |
| `analysis/statistical_tests.py` | All 8 individual tests with p-values |
| `analysis/seasonal_detector.py` | STL + FFT + ACF majority-vote seasonality |
| `selection/model_registry.py` | Declarative `requires/prefers/dislikes/disqualify` rules per model |
| `selection/scorer.py` | `score_all_models(fp_dict)` + `_eval_condition()` |
| `selection/recommender.py` | `Recommender` class — full pipeline entry point |

## Scoring Logic

- `+20` per **required** condition met; −∞ (disqualified) if any required is NOT met
- −∞ if any **disqualify** condition IS met, or `n_obs < min_obs`
- `+10` / `−5` per **preferred** condition met/missed
- `−3` per **disliked** condition met
- Tiebreaker: lower `complexity` in `config.py` wins

Confidence tiers: `HIGH` ≥ 60, `MEDIUM` ≥ 30, `LOW` < 30.

## Condition String Format

```python
"autocorrelated"          # fp["autocorrelated"] is True
"not_seasonal"            # fp["seasonal"] is False
"series_length==short"    # fp["series_length"] == "short"
```

Series length buckets: `short` ≤ 50, `medium` ≤ 200, `long` ≤ 1000, `very_long` > 1000.

## Adding a New Model

1. Add entry to `MODEL_REGISTRY` in `selection/model_registry.py`
2. Add complexity score to `MODEL_COMPLEXITY` in `config.py`
3. Add expectation to `test_e2e_all_scenarios()` in `tests/test_suite.py`

## Dependencies

```bash
pip install -r ts_recommender/requirements.txt
```

Core: `numpy`, `pandas`, `scipy`, `statsmodels`, `pymannkendall`, `openpyxl`, `xlrd`.
