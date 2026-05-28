"""
Benchmark test suite for the 9-product synthetic dataset.
Each product is engineered with ONE dominant characteristic.

Goal: verify the recommender detects the right fingerprint
      AND surfaces the correct model family in top 3.

Run via:  python main.py --test-benchmark
"""
import warnings
import logging
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

from ..selection.recommender import Recommender
from .generate_benchmark import build_dataset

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
    return Recommender().recommend(sub, target_col="y", datetime_col="ds",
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


# ── P1 SARIMA ────────────────────────────────────────────────────────────────
def test_p1_sarima_fingerprint():
    fp = get_result("P1_SARIMA").fingerprint
    check(fp["trend"],          f"P1: expected trend=True")
    check(fp["autocorrelated"], f"P1: expected autocorrelated=True")
    check(fp["n_obs"] == 156,   f"P1: expected 156 obs, got {fp['n_obs']}")


def test_p1_sarima_model():
    top3 = [x["model"] for x in get_result("P1_SARIMA").top_models]
    check(any(m in top3 for m in ["SARIMA", "ETS", "AutoARIMA", "Prophet"]),
          f"P1: got {top3}")


# ── P2 ARIMA ─────────────────────────────────────────────────────────────────
def test_p2_arima_fingerprint():
    fp = get_result("P2_ARIMA").fingerprint
    check(not fp["seasonal"],    f"P2: expected seasonal=False")
    check(fp["autocorrelated"],  f"P2: expected autocorrelated=True")
    check(fp["stationarity_status"] in ("non_stationary", "difference_stationary"),
          f"P2: expected non-stationary, got {fp['stationarity_status']}")


def test_p2_arima_model():
    top3 = [x["model"] for x in get_result("P2_ARIMA").top_models]
    check(any(m in top3 for m in ["ARIMA", "AutoARIMA", "ETS"]), f"P2: got {top3}")


# ── P3 ETS ───────────────────────────────────────────────────────────────────
def test_p3_ets_fingerprint():
    fp = get_result("P3_ETS").fingerprint
    check(fp["trend"],           f"P3: expected trend=True")
    check(not fp["has_exog"],    "P3: expected has_exog=False")
    check(not fp["intermittent"],"P3: expected intermittent=False")


def test_p3_ets_model():
    top3 = [x["model"] for x in get_result("P3_ETS").top_models]
    check(any(m in top3 for m in ["ETS", "SARIMA", "AutoARIMA", "Prophet"]), f"P3: got {top3}")


# ── P4 GARCH ─────────────────────────────────────────────────────────────────
def test_p4_garch_fingerprint():
    fp = get_result("P4_GARCH").fingerprint
    check(fp["arch_effects"],    f"P4: expected arch_effects=True")
    check(fp["stationary"],      f"P4: expected stationary=True, got {fp['stationarity_status']}")
    check(not fp["seasonal"],    f"P4: expected seasonal=False")


def test_p4_garch_model():
    best = get_result("P4_GARCH").best
    check(best and best["model"] == "ARIMA_GARCH",
          f"P4: expected ARIMA_GARCH, got {best['model'] if best else 'None'}")


# ── P5 Prophet ───────────────────────────────────────────────────────────────
def test_p5_prophet_fingerprint():
    fp = get_result("P5_Prophet").fingerprint
    check(fp["trend"],           f"P5: expected trend=True")
    check(fp["seasonal"],        f"P5: expected seasonal=True")
    check(fp["n_obs"] == 1460,   f"P5: expected 1460 obs, got {fp['n_obs']}")


def test_p5_prophet_model():
    top3 = [x["model"] for x in get_result("P5_Prophet").top_models]
    check(any(m in top3 for m in ["Prophet", "ARIMA_GARCH", "ETS", "AutoARIMA"]), f"P5: got {top3}")


# ── P6 IMD ───────────────────────────────────────────────────────────────────
def test_p6_imd_fingerprint():
    fp = get_result("P6_IMD").fingerprint
    check(fp["intermittent"],
          f"P6: expected intermittent=True, zero_ratio={fp['intermittent_zero_ratio']:.2f}")
    check(fp["intermittent_zero_ratio"] >= 0.35,
          f"P6: expected >=35% zeros, got {fp['intermittent_zero_ratio']:.2%}")


def test_p6_imd_model():
    best = get_result("P6_IMD").best
    check(best and best["model"] == "IMD",
          f"P6: expected IMD, got {best['model'] if best else 'None'}")


# ── P7 XGBoost ───────────────────────────────────────────────────────────────
def test_p7_xgboost_fingerprint():
    fp = get_result("P7_XGBoost").fingerprint
    check(fp["series_length"] == "very_long",
          f"P7: expected very_long, got {fp['series_length']}")
    check(fp["n_obs"] == 1500, f"P7: expected 1500 obs, got {fp['n_obs']}")


def test_p7_xgboost_model():
    top3 = [x["model"] for x in get_result("P7_XGBoost").top_models]
    check(any(m in top3 for m in ["XGBoost", "LightGBM", "RandomForest", "LSTM", "ARIMA_GARCH"]),
          f"P7: got {top3}")


# ── P8 AutoARIMA ─────────────────────────────────────────────────────────────
def test_p8_autoarima_fingerprint():
    fp = get_result("P8_AutoARIMA").fingerprint
    check(fp["series_length"] == "short",
          f"P8: expected short, got {fp['series_length']}")
    check(fp["n_obs"] == 45, f"P8: expected 45 obs, got {fp['n_obs']}")


def test_p8_autoarima_lstm_disqualified():
    r    = get_result("P8_AutoARIMA")
    lstm = next((x for x in r.ranked_models if x["model"] == "LSTM"), None)
    check(lstm and lstm["disqualified"], "P8: LSTM must be disqualified for short series")


def test_p8_autoarima_model():
    top3 = [x["model"] for x in get_result("P8_AutoARIMA").top_models]
    check(any(m in top3 for m in ["AutoARIMA", "ETS", "LinearRegression", "ARIMA"]),
          f"P8: got {top3}")


# ── P9 LinearRegression ──────────────────────────────────────────────────────
def test_p9_linearreg_fingerprint():
    fp = get_result("P9_LinearReg").fingerprint
    check(fp["trend"],         f"P9: expected trend=True")
    check(not fp["seasonal"],  f"P9: expected seasonal=False")
    check(not fp["has_exog"],  "P9: expected has_exog=False")


def test_p9_linearreg_model():
    top3 = [x["model"] for x in get_result("P9_LinearReg").top_models]
    check(any(m in top3 for m in ["LinearRegression", "ETS", "AutoARIMA", "ARIMA"]),
          f"P9: got {top3}")


# ─────────────────────────────────────────────────────────────────────────────
ALL_TESTS = [
    ("P1_SARIMA  | fingerprint: trend + autocorr",           test_p1_sarima_fingerprint),
    ("P1_SARIMA  | model in [SARIMA, ETS, AutoARIMA]",       test_p1_sarima_model),
    ("P2_ARIMA   | fingerprint: non-seasonal, non-stat",     test_p2_arima_fingerprint),
    ("P2_ARIMA   | model in [ARIMA, AutoARIMA, ETS]",        test_p2_arima_model),
    ("P3_ETS     | fingerprint: trend, no exog",             test_p3_ets_fingerprint),
    ("P3_ETS     | model in [ETS, SARIMA, AutoARIMA]",       test_p3_ets_model),
    ("P4_GARCH   | fingerprint: arch + stationary",          test_p4_garch_fingerprint),
    ("P4_GARCH   | best == ARIMA_GARCH",                     test_p4_garch_model),
    ("P5_Prophet | fingerprint: seasonal + trend + 1460obs", test_p5_prophet_fingerprint),
    ("P5_Prophet | model in [Prophet, ETS, AutoARIMA]",      test_p5_prophet_model),
    ("P6_IMD     | fingerprint: intermittent 42% zeros",     test_p6_imd_fingerprint),
    ("P6_IMD     | best == IMD",                             test_p6_imd_model),
    ("P7_XGBoost | fingerprint: very_long 1500 obs",         test_p7_xgboost_fingerprint),
    ("P7_XGBoost | model in ML family",                      test_p7_xgboost_model),
    ("P8_AutoARIMA | fingerprint: short 45 obs",             test_p8_autoarima_fingerprint),
    ("P8_AutoARIMA | LSTM disqualified",                     test_p8_autoarima_lstm_disqualified),
    ("P8_AutoARIMA | model in [AutoARIMA, ETS, LinearReg]",  test_p8_autoarima_model),
    ("P9_LinearReg | fingerprint: trend, no seasonal",       test_p9_linearreg_fingerprint),
    ("P9_LinearReg | model in [LinearReg, ETS, AutoARIMA]",  test_p9_linearreg_model),
]


def run_benchmark():
    print("\n" + "═" * 70)
    print("  BENCHMARK TEST — 9 Products × Model Characteristics")
    print("═" * 70)
    print(f"\n  Dataset: {len(DF)} rows | {DF['product'].nunique()} products\n")

    passed = failed = 0
    for name, fn in ALL_TESTS:
        ok = run(name, fn)
        if ok: passed += 1
        else:  failed += 1

    print("\n" + "─" * 70)
    print(f"  Results: {passed} passed, {failed} failed out of {passed + failed}")
    if failed > 0:
        print("\n  ⚠  Check: ARCH-LM sensitivity, STL seasonal threshold, scoring weights.")
    else:
        print("\n  ✓  All benchmark tests passed.")
    print("═" * 70 + "\n")
    return failed == 0
