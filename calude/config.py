"""
config.py
=========
Central configuration for the Time Series Model Recommender.
All thresholds, scoring weights, and constants live here — never hardcoded elsewhere.
"""

# ─────────────────────────────────────────────
#  Statistical Test Thresholds
# ─────────────────────────────────────────────
PVALUE_THRESHOLD        = 0.05   # significance level for all hypothesis tests
ADF_PVALUE              = 0.05   # ADF test: reject H0 (unit root) → stationary
KPSS_PVALUE             = 0.05   # KPSS test: reject H0 (stationary) → non-stationary
LJUNGBOX_PVALUE         = 0.05   # Ljung-Box: reject H0 (no autocorr) → autocorrelated
ARCHLM_PVALUE           = 0.05   # ARCH-LM: reject H0 (no ARCH) → volatility clustering
MANNKENDALL_PVALUE      = 0.05   # Mann-Kendall trend test
NORMALITY_PVALUE        = 0.05   # Jarque-Bera normality test

# ─────────────────────────────────────────────
#  Series Length Buckets (number of observations)
# ─────────────────────────────────────────────
LENGTH_SHORT_MAX        = 50
LENGTH_MEDIUM_MAX       = 200
LENGTH_LONG_MAX         = 1000
# > 1000 → "very_long"

# ─────────────────────────────────────────────
#  Seasonality Detection
# ─────────────────────────────────────────────
SEASONAL_STRENGTH_MIN   = 0.35   # min STL seasonal strength to flag as seasonal
TREND_STRENGTH_MIN      = 0.30   # min STL trend strength to flag as trending
ACF_SEASONAL_MIN_CORR   = 0.20   # min ACF value at seasonal lag to confirm
FFT_PEAK_PROMINENCE     = 0.10   # relative prominence for FFT peak detection
MULTI_SEASONAL_MIN_PEAKS= 2      # number of FFT peaks to call multi-seasonal

# ─────────────────────────────────────────────
#  Intermittent Demand
# ─────────────────────────────────────────────
INTERMITTENT_ZERO_RATIO = 0.20   # >20% zeros → flag as intermittent demand

# ─────────────────────────────────────────────
#  Scoring Weights
# ─────────────────────────────────────────────
SCORE_REQUIRES_MET      = 20     # per required condition met
SCORE_PREFERS_MET       = 10     # per preferred condition met
SCORE_PREFERS_MISS      = -5     # per preferred condition not met
SCORE_DISQUALIFIED      = float('-inf')

# ─────────────────────────────────────────────
#  Model Complexity / Parsimony (tiebreaker — lower is simpler)
# ─────────────────────────────────────────────
MODEL_COMPLEXITY = {
    "LinearRegression": 1,
    "ETS":              2,
    "IMD":              2,
    "ARIMA":            3,
    "AutoARIMA":        3,
    "SARIMA":           4,
    "ARIMAX":           4,
    "SARIMAX":          5,
    "VARMAX":           5,
    "ARIMA_GARCH":      5,
    "Prophet":          5,
    "RandomForest":     6,
    "XGBoost":          7,
    "LightGBM":         7,
    "LSTM":             9,
}

# ─────────────────────────────────────────────
#  Confidence Tiers (based on final score)
# ─────────────────────────────────────────────
CONFIDENCE_HIGH_MIN     = 60
CONFIDENCE_MEDIUM_MIN   = 30

# ─────────────────────────────────────────────
#  Frequency → Canonical Period Mapping
# ─────────────────────────────────────────────
FREQ_TO_PERIOD = {
    "H":  24,    # hourly → daily cycle
    "D":  7,     # daily → weekly cycle
    "W":  52,    # weekly → yearly
    "M":  12,    # monthly → yearly
    "Q":  4,     # quarterly → yearly
    "Y":  1,     # annual → no seasonality
    "B":  5,     # business daily → weekly
}

# ─────────────────────────────────────────────
#  Logging
# ─────────────────────────────────────────────
LOG_LEVEL = "INFO"   # DEBUG for full test-level logging
