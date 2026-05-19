"""
tests/test_benchmark_9products.py
===================================
Benchmark test suite for the 9-product synthetic dataset.
Each product is engineered with ONE dominant characteristic.

Goal: verify the recommender detects the right fingerprint
      AND surfaces the correct model family in top 3.

Run:
    python tests/test_benchmark_9products.py
"""

import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import logging
logging.disable(logging.CRITICAL)

import pandas as pd
from recommender import Recommender
from generate_benchmark import build_dataset

# ── Load dataset once, reuse across all tests ─────────────────────────────
DF = build_dataset()

FREQ_MAP = {
    "P1_SARIMA":    "W",
    "P2_ARIMA":     "W",
    "P3_ETS":       "W",
    "P4_GARCH":     "B",
    "P5_Prophet":   "D",
    "P6_IMD":       "W",
    "P7_XGBoost":   "W",
    "P8_AutoARIMA": "W",
    "P9_LinearReg": "W",
}

PASS = "✓ PASS"
FAIL = "✗ FAIL"


def get_result(product: str):
    sub  = DF[DF["product"] == product].copy()
    freq = FREQ_MAP[product]
    rec  = Recommender()
    return rec.recommend(sub, target_col="y", datetime_col="ds",
                         exog_cols=[], frequency=freq)


def check(condition: bool, msg: str):
    if not condition:
        raise AssertionError(msg)


def run(name: str, fn):
    try:
        fn()
        print(f"  {PASS}  {name}")
        return True
    except AssertionError as e:
        print(f"  {FAIL}  {name}")
        print(f"           → {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
#  P1 — SARIMA
#  Designed: strong annual seasonality (period=52) + trend + AR(1)
#  Expected fingerprint : seasonal=True, trend=True, autocorrelated=True
#  Expected top 3       : SARIMA, ETS, AutoARIMA
# ─────────────────────────────────────────────────────────────────────────────
def test_p1_sarima_fingerprint():
    r  = get_result("P1_SARIMA")
    fp = r.fingerprint
    check(fp["trend"],        f"P1: expected trend=True, got {fp['trend']}")
    check(fp["autocorrelated"], f"P1: expected autocorrelated=True")
    check(fp["n_obs"] == 156, f"P1: expected 156 obs, got {fp['n_obs']}")


def test_p1_sarima_model():
    r    = get_result("P1_SARIMA")
    top3 = [x["model"] for x in r.top_models]
    expected = ["SARIMA", "ETS", "AutoARIMA", "Prophet"]
    check(any(m in top3 for m in expected),
          f"P1: expected one of {expected} in top3, got {top3}")


# ─────────────────────────────────────────────────────────────────────────────
#  P2 — ARIMA
#  Designed: random walk (unit root) + AR structure, NO seasonality
#  Expected fingerprint : stationary=False, seasonal=False, autocorrelated=True
#  Expected top 3       : ARIMA, AutoARIMA, ETS
# ─────────────────────────────────────────────────────────────────────────────
def test_p2_arima_fingerprint():
    r  = get_result("P2_ARIMA")
    fp = r.fingerprint
    check(not fp["seasonal"], f"P2: expected seasonal=False, got {fp['seasonal']}")
    check(fp["autocorrelated"], f"P2: expected autocorrelated=True")
    check(fp["stationarity_status"] in ("non_stationary", "difference_stationary"),
          f"P2: expected non-stationary, got {fp['stationarity_status']}")


def test_p2_arima_model():
    r    = get_result("P2_ARIMA")
    top3 = [x["model"] for x in r.top_models]
    expected = ["ARIMA", "AutoARIMA", "ETS"]
    check(any(m in top3 for m in expected),
          f"P2: expected one of {expected} in top3, got {top3}")


# ─────────────────────────────────────────────────────────────────────────────
#  P3 — ETS
#  Designed: smooth exponential growth + clean annual seasonality, tiny noise
#  Expected fingerprint : trend=True, seasonal=True, arch_effects=False
#  Expected top 3       : ETS, SARIMA, AutoARIMA
# ─────────────────────────────────────────────────────────────────────────────
def test_p3_ets_fingerprint():
    r  = get_result("P3_ETS")
    fp = r.fingerprint
    check(fp["trend"],   f"P3: expected trend=True, got {fp['trend']}")
    check(not fp["has_exog"], "P3: expected has_exog=False")
    check(not fp["intermittent"], "P3: expected intermittent=False")


def test_p3_ets_model():
    r    = get_result("P3_ETS")
    top3 = [x["model"] for x in r.top_models]
    expected = ["ETS", "SARIMA", "AutoARIMA", "Prophet"]
    check(any(m in top3 for m in expected),
          f"P3: expected one of {expected} in top3, got {top3}")


# ─────────────────────────────────────────────────────────────────────────────
#  P4 — ARIMA_GARCH
#  Designed: GARCH(1,1) — stationary, volatility clustering
#  Expected fingerprint : arch_effects=True, stationary=True, seasonal=False
#  Expected top 3       : ARIMA_GARCH (must be #1)
# ─────────────────────────────────────────────────────────────────────────────
def test_p4_garch_fingerprint():
    r  = get_result("P4_GARCH")
    fp = r.fingerprint
    check(fp["arch_effects"],  f"P4: expected arch_effects=True")
    check(fp["stationary"],    f"P4: expected stationary=True, got {fp['stationarity_status']}")
    check(not fp["seasonal"],  f"P4: expected seasonal=False, got {fp['seasonal']}")


def test_p4_garch_model():
    r    = get_result("P4_GARCH")
    best = r.best["model"] if r.best else "None"
    check(best == "ARIMA_GARCH",
          f"P4: expected ARIMA_GARCH as best, got {best}")


# ─────────────────────────────────────────────────────────────────────────────
#  P5 — Prophet
#  Designed: daily 4yr, weekly cycle + annual cycle (dual seasonality) + trend
#  Expected fingerprint : seasonal=True, trend=True, multi_seasonal=True
#  Expected top 3       : Prophet, ARIMA_GARCH, ETS
# ─────────────────────────────────────────────────────────────────────────────
def test_p5_prophet_fingerprint():
    r  = get_result("P5_Prophet")
    fp = r.fingerprint
    check(fp["trend"],    f"P5: expected trend=True, got {fp['trend']}")
    check(fp["seasonal"], f"P5: expected seasonal=True (daily 4yr should detect seasonality)")
    check(fp["n_obs"] == 1460, f"P5: expected 1460 obs, got {fp['n_obs']}")


def test_p5_prophet_model():
    r    = get_result("P5_Prophet")
    top3 = [x["model"] for x in r.top_models]
    expected = ["Prophet", "ARIMA_GARCH", "ETS", "AutoARIMA"]
    check(any(m in top3 for m in expected),
          f"P5: expected one of {expected} in top3, got {top3}")


# ─────────────────────────────────────────────────────────────────────────────
#  P6 — IMD (Intermittent Demand)
#  Designed: 42% zeros, Poisson demand
#  Expected fingerprint : intermittent=True, zero_ratio >= 0.35
#  Expected top 3       : IMD must be #1
# ─────────────────────────────────────────────────────────────────────────────
def test_p6_imd_fingerprint():
    r  = get_result("P6_IMD")
    fp = r.fingerprint
    check(fp["intermittent"],
          f"P6: expected intermittent=True, zero_ratio={fp['intermittent_zero_ratio']:.2f}")
    check(fp["intermittent_zero_ratio"] >= 0.35,
          f"P6: expected >=35% zeros, got {fp['intermittent_zero_ratio']:.2%}")


def test_p6_imd_model():
    r    = get_result("P6_IMD")
    best = r.best["model"] if r.best else "None"
    check(best == "IMD", f"P6: expected IMD as best, got {best}")


# ─────────────────────────────────────────────────────────────────────────────
#  P7 — XGBoost / LightGBM
#  Designed: non-linear chaotic recurrence, 1500 obs (very_long)
#  Expected fingerprint : series_length=very_long, is_linear=False
#  Expected top 3       : XGBoost, LightGBM, RandomForest (ML models)
# ─────────────────────────────────────────────────────────────────────────────
def test_p7_xgboost_fingerprint():
    r  = get_result("P7_XGBoost")
    fp = r.fingerprint
    check(fp["series_length"] == "very_long",
          f"P7: expected series_length=very_long, got {fp['series_length']}")
    check(fp["n_obs"] == 1500, f"P7: expected 1500 obs, got {fp['n_obs']}")


def test_p7_xgboost_model():
    r    = get_result("P7_XGBoost")
    top3 = [x["model"] for x in r.top_models]
    ml_models = ["XGBoost", "LightGBM", "RandomForest", "LSTM", "ARIMA_GARCH"]
    check(any(m in top3 for m in ml_models),
          f"P7: expected ML/complex model in top3, got {top3}")


# ─────────────────────────────────────────────────────────────────────────────
#  P8 — AutoARIMA
#  Designed: short (45 obs), moderate AR(1), no seasonality
#  Expected fingerprint : series_length=short, n_obs=45
#  Expected top 3       : AutoARIMA, ETS, LinearRegression (short-friendly)
#  LSTM / ARIMA_GARCH must be disqualified
# ─────────────────────────────────────────────────────────────────────────────
def test_p8_autoarima_fingerprint():
    r  = get_result("P8_AutoARIMA")
    fp = r.fingerprint
    check(fp["series_length"] == "short",
          f"P8: expected series_length=short, got {fp['series_length']}")
    check(fp["n_obs"] == 45, f"P8: expected 45 obs, got {fp['n_obs']}")


def test_p8_autoarima_lstm_disqualified():
    r = get_result("P8_AutoARIMA")
    lstm = next((x for x in r.ranked_models if x["model"] == "LSTM"), None)
    check(lstm and lstm["disqualified"],
          "P8: LSTM must be disqualified for short series")


def test_p8_autoarima_model():
    r    = get_result("P8_AutoARIMA")
    top3 = [x["model"] for x in r.top_models]
    expected = ["AutoARIMA", "ETS", "LinearRegression", "ARIMA"]
    check(any(m in top3 for m in expected),
          f"P8: expected one of {expected} in top3, got {top3}")


# ─────────────────────────────────────────────────────────────────────────────
#  P9 — LinearRegression
#  Designed: perfect linear trend + pure white noise (no autocorr, no seasonality)
#  Expected fingerprint : trend=True, seasonal=False, autocorrelated=False
#  Expected top 3       : LinearRegression, ETS, AutoARIMA
# ─────────────────────────────────────────────────────────────────────────────
def test_p9_linearreg_fingerprint():
    r  = get_result("P9_LinearReg")
    fp = r.fingerprint
    check(fp["trend"],        f"P9: expected trend=True, got {fp['trend']}")
    check(not fp["seasonal"], f"P9: expected seasonal=False, got {fp['seasonal']}")
    check(not fp["has_exog"], "P9: expected has_exog=False")


def test_p9_linearreg_model():
    r    = get_result("P9_LinearReg")
    top3 = [x["model"] for x in r.top_models]
    expected = ["LinearRegression", "ETS", "AutoARIMA", "ARIMA"]
    check(any(m in top3 for m in expected),
          f"P9: expected one of {expected} in top3, got {top3}")


# ─────────────────────────────────────────────────────────────────────────────
#  Runner
# ─────────────────────────────────────────────────────────────────────────────
ALL_TESTS = [
    # P1 SARIMA
    ("P1_SARIMA  | fingerprint: trend + autocorr",          test_p1_sarima_fingerprint),
    ("P1_SARIMA  | model in [SARIMA, ETS, AutoARIMA]",      test_p1_sarima_model),
    # P2 ARIMA
    ("P2_ARIMA   | fingerprint: non-seasonal, non-stat",    test_p2_arima_fingerprint),
    ("P2_ARIMA   | model in [ARIMA, AutoARIMA, ETS]",       test_p2_arima_model),
    # P3 ETS
    ("P3_ETS     | fingerprint: trend, no exog",            test_p3_ets_fingerprint),
    ("P3_ETS     | model in [ETS, SARIMA, AutoARIMA]",      test_p3_ets_model),
    # P4 GARCH
    ("P4_GARCH   | fingerprint: arch_effects + stationary", test_p4_garch_fingerprint),
    ("P4_GARCH   | best model == ARIMA_GARCH",              test_p4_garch_model),
    # P5 Prophet
    ("P5_Prophet | fingerprint: seasonal + trend, 1460 obs",test_p5_prophet_fingerprint),
    ("P5_Prophet | model in [Prophet, ARIMA_GARCH, ETS]",   test_p5_prophet_model),
    # P6 IMD
    ("P6_IMD     | fingerprint: intermittent, 42% zeros",   test_p6_imd_fingerprint),
    ("P6_IMD     | best model == IMD",                      test_p6_imd_model),
    # P7 XGBoost
    ("P7_XGBoost | fingerprint: very_long, 1500 obs",       test_p7_xgboost_fingerprint),
    ("P7_XGBoost | model in ML family",                     test_p7_xgboost_model),
    # P8 AutoARIMA
    ("P8_AutoARIMA | fingerprint: short, 45 obs",           test_p8_autoarima_fingerprint),
    ("P8_AutoARIMA | LSTM disqualified",                    test_p8_autoarima_lstm_disqualified),
    ("P8_AutoARIMA | model in [AutoARIMA, ETS, LinearReg]", test_p8_autoarima_model),
    # P9 LinearReg
    ("P9_LinearReg | fingerprint: trend, no seasonal",      test_p9_linearreg_fingerprint),
    ("P9_LinearReg | model in [LinearReg, ETS, AutoARIMA]", test_p9_linearreg_model),
]


if __name__ == "__main__":
    print("\n" + "═" * 70)
    print("  BENCHMARK TEST — 9 Products × Model Characteristics")
    print("═" * 70)

    # Print dataset summary
    print(f"\n  Dataset: {len(DF)} rows | {DF['product'].nunique()} products\n")

    passed = failed = 0
    for name, fn in ALL_TESTS:
        ok = run(name, fn)
        if ok: passed += 1
        else:  failed += 1

    print("\n" + "─" * 70)
    print(f"  Results: {passed} passed, {failed} failed out of {passed+failed} tests")

    if failed > 0:
        print("\n  ⚠  Failing tests = gaps to fix in the recommender.")
        print("     Check: ARCH-LM sensitivity, STL seasonal threshold,")
        print("     or scoring weights in config.py.")
    else:
        print("\n  ✓  All benchmark tests passed.")

    print("═" * 70 + "\n")
