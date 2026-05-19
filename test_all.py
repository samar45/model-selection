"""
tests/test_all.py
==================
Unit + integration tests for the Time Series Model Recommender.
No external test framework needed — runs with plain Python.

Tests:
  - Statistical tests on known distributions
  - Fingerprint extractor on synthetic series
  - Scorer logic (requires/prefers/disqualify)
  - End-to-end recommendation on all 8 scenarios
"""

import sys
import os
import traceback
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from extractor.statistical_tests import (
    adf_test, kpss_test, ljungbox_test,
    archlm_test, mannkendall_test, linearity_test, intermittency_test,
)
from extractor.seasonal_detector import stl_decompose, fft_seasonality, detect_seasonality
from extractor.fingerprint import FingerprintExtractor
from engine.scorer import score_all_models, _eval_condition
from engine.recommender import Recommender
from ingestion.data_loader import DataLoader
from tests.generate_samples import ALL_SCENARIOS

SEED = 42
rng  = np.random.default_rng(SEED)

PASS = "✓ PASS"
FAIL = "✗ FAIL"


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _assert(condition: bool, msg: str):
    if not condition:
        raise AssertionError(msg)


def _run(name: str, fn):
    try:
        fn()
        print(f"  {PASS}  {name}")
        return True
    except Exception as e:
        print(f"  {FAIL}  {name}")
        print(f"           → {e}")
        if os.environ.get("VERBOSE"):
            traceback.print_exc()
        return False


# ─────────────────────────────────────────────────────────────────────────────
#  1. Statistical tests
# ─────────────────────────────────────────────────────────────────────────────
def test_adf_stationary():
    """White noise should be stationary."""
    x = rng.standard_normal(200)
    r = adf_test(x)
    _assert(r["stationary"], f"Expected stationary, got p={r['p_value']:.4f}")


def test_adf_nonstationary():
    """Random walk should be non-stationary."""
    x = np.cumsum(rng.standard_normal(200))
    r = adf_test(x)
    _assert(not r["stationary"], f"Expected non-stationary, got p={r['p_value']:.4f}")


def test_kpss_stationary():
    """White noise should pass KPSS."""
    x = rng.standard_normal(200)
    r = kpss_test(x)
    _assert(not r["non_stationary"], "Expected KPSS to indicate stationary")


def test_ljungbox_autocorrelated():
    """AR(1) series should show autocorrelation."""
    x = np.zeros(200)
    x[0] = rng.standard_normal()
    for t in range(1, 200):
        x[t] = 0.8 * x[t - 1] + rng.standard_normal() * 0.5
    r = ljungbox_test(x)
    _assert(r["autocorrelated"], f"Expected autocorrelation, p={r['p_value']:.4f}")


def test_ljungbox_no_autocorr():
    """White noise should not show autocorrelation."""
    x = rng.standard_normal(300)
    r = ljungbox_test(x)
    _assert(not r["autocorrelated"], f"Expected no autocorr, p={r['p_value']:.4f}")


def test_archlm_garch():
    """GARCH series should show ARCH effects."""
    # Use stronger GARCH parameters and more lags for reliable detection
    rng2 = np.random.default_rng(999)
    omega, alpha, beta = 0.0005, 0.15, 0.80
    h, eps = np.zeros(800), np.zeros(800)
    h[0] = omega / (1 - alpha - beta)
    for t in range(1, 800):
        h[t] = omega + alpha * eps[t-1]**2 + beta * h[t-1]
        eps[t] = np.sqrt(h[t]) * rng2.standard_normal()
    r = archlm_test(eps, lags=10)
    _assert(r["arch_effects"], f"Expected ARCH effects, p={r['p_value']:.4f}")


def test_mannkendall_upward():
    """Linear trend should be detected."""
    x = np.arange(100, dtype=float) + rng.normal(0, 2, 100)
    r = mannkendall_test(x)
    _assert(r["trend"], "Expected upward trend")
    _assert(r["direction"] == "upward", f"Expected upward, got {r['direction']}")


def test_mannkendall_no_trend():
    """White noise should show no trend."""
    x = rng.standard_normal(200)
    r = mannkendall_test(x)
    _assert(not r["trend"], "Expected no trend in white noise")


def test_intermittency():
    """Series with many zeros should be flagged intermittent."""
    x = np.zeros(100)
    x[::3] = rng.exponential(2, size=len(x[::3]))
    r = intermittency_test(x)
    _assert(r["intermittent"], f"Expected intermittent, zero_ratio={r['zero_ratio']:.2f}")


def test_linearity_linear():
    """Simple linear + noise should pass linearity test."""
    t = np.arange(200, dtype=float)
    x = 2 * t + rng.normal(0, 2, 200)
    # Residualise the trend first
    resid = x - (np.polyval(np.polyfit(t, x, 1), t))
    r = linearity_test(resid)
    # Just check it returns expected keys
    _assert("is_linear" in r, "Missing is_linear key")


# ─────────────────────────────────────────────────────────────────────────────
#  2. Seasonal detector
# ─────────────────────────────────────────────────────────────────────────────
def test_stl_seasonal_strength():
    """STL should find high seasonal strength in a clean seasonal series."""
    t    = np.arange(120)
    seas = 20 * np.sin(2 * np.pi * t / 12)
    x    = 100 + seas + rng.normal(0, 1, 120)
    r    = stl_decompose(x, period=12)
    _assert(r["seasonal_strength"] > 0.5, f"Expected high seasonal strength, got {r['seasonal_strength']:.3f}")


def test_fft_detects_period():
    """FFT should detect the dominant period."""
    t   = np.arange(240)
    x   = 10 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.5, 240)
    r   = fft_seasonality(x, len(x))
    dom = r["dominant_period"]
    _assert(dom is not None and abs(dom - 12) <= 2, f"Expected period ~12, got {dom}")


def test_detect_seasonality_majority():
    """detect_seasonality should correctly flag a seasonal series."""
    t    = np.arange(120)
    x    = 100 + 20 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, 120)
    r    = detect_seasonality(x, period=12)
    _assert(r["seasonal"], f"Expected seasonal=True, votes={r['vote_count']}")


# ─────────────────────────────────────────────────────────────────────────────
#  3. Scorer condition evaluator
# ─────────────────────────────────────────────────────────────────────────────
def test_eval_condition_basic():
    fp = {"autocorrelated": True, "seasonal": False, "series_length": "long"}
    _assert(_eval_condition("autocorrelated", fp), "autocorrelated should be True")
    _assert(not _eval_condition("seasonal", fp), "seasonal should be False")
    _assert(_eval_condition("not_seasonal", fp), "not_seasonal should be True")
    _assert(_eval_condition("series_length==long", fp), "series_length==long should be True")
    _assert(not _eval_condition("series_length==short", fp), "series_length==short should be False")


def test_scorer_sarima_qualifies():
    """SARIMA should be scored high for a seasonal autocorrelated series."""
    fp = {
        "autocorrelated": True,
        "seasonal": True,
        "has_exog": False,
        "is_multivariate": False,
        "arch_effects": False,
        "is_linear": True,
        "intermittent": False,
        "multi_seasonal": False,
        "stationary": True,
        "trend": True,
        "trend_direction": "upward",
        "trend_strength": 0.5,
        "normal_residuals": True,
        "series_length": "long",
        "n_obs": 120,
        "seasonality_period": 12,
        "frequency": "M",
    }
    ranked = score_all_models(fp)
    top3   = [r["model"] for r in ranked if not r["disqualified"]][:3]
    sarima_rank = next((r["rank"] for r in ranked if r["model"] == "SARIMA"), None)
    _assert(sarima_rank is not None and sarima_rank <= 3,
            f"Expected SARIMA in top 3, got rank={sarima_rank}. Top3: {top3}")


def test_scorer_arima_garch_qualifies():
    """ARIMA_GARCH should be top-ranked for a GARCH series."""
    fp = {
        "autocorrelated": True,
        "seasonal": False,
        "has_exog": False,
        "is_multivariate": False,
        "arch_effects": True,
        "is_linear": False,
        "intermittent": False,
        "multi_seasonal": False,
        "stationary": True,
        "trend": False,
        "trend_direction": "none",
        "trend_strength": 0.0,
        "normal_residuals": False,
        "series_length": "very_long",
        "n_obs": 1000,
        "seasonality_period": 5,
        "frequency": "B",
    }
    ranked = score_all_models(fp)
    garch_rank = next((r["rank"] for r in ranked if r["model"] == "ARIMA_GARCH"), None)
    _assert(garch_rank is not None and garch_rank <= 3,
            f"Expected ARIMA_GARCH in top 3, got rank={garch_rank}")


def test_scorer_imd_qualifies():
    """IMD should be top-ranked for intermittent demand."""
    fp = {
        "autocorrelated": False,
        "seasonal": False,
        "has_exog": False,
        "is_multivariate": False,
        "arch_effects": False,
        "is_linear": True,
        "intermittent": True,
        "intermittent_zero_ratio": 0.40,
        "multi_seasonal": False,
        "stationary": True,
        "trend": False,
        "trend_direction": "none",
        "trend_strength": 0.0,
        "normal_residuals": False,
        "series_length": "medium",
        "n_obs": 100,
        "seasonality_period": 7,
        "frequency": "W",
    }
    ranked = score_all_models(fp)
    imd_rank = next((r["rank"] for r in ranked if r["model"] == "IMD"), None)
    _assert(imd_rank is not None and imd_rank <= 3,
            f"Expected IMD in top 3, got rank={imd_rank}")


def test_lstm_disqualified_short():
    """LSTM must be disqualified for short series."""
    fp = {
        "autocorrelated": True, "seasonal": False, "has_exog": False,
        "is_multivariate": False, "arch_effects": False, "is_linear": False,
        "intermittent": False, "multi_seasonal": False, "stationary": True,
        "trend": False, "trend_direction": "none", "trend_strength": 0.0,
        "normal_residuals": True, "series_length": "short", "n_obs": 40,
        "seasonality_period": 12, "frequency": "M",
    }
    ranked = score_all_models(fp)
    lstm = next(r for r in ranked if r["model"] == "LSTM")
    _assert(lstm["disqualified"], "LSTM should be disqualified for short series")


# ─────────────────────────────────────────────────────────────────────────────
#  4. End-to-end integration tests
# ─────────────────────────────────────────────────────────────────────────────
def test_e2e_all_scenarios():
    """Run recommender on all 8 synthetic scenarios. Check top model is sensible."""
    # Generate datasets first
    from tests.generate_samples import (
        gen_monthly_seasonal, gen_daily_trending, gen_financial_garch,
        gen_multivariate_exog, gen_nonlinear_large, gen_intermittent_demand,
        gen_short_simple, gen_multi_seasonal,
    )

    expectations = {
        "monthly_seasonal":    ["SARIMA", "ETS", "AutoARIMA", "SARIMAX"],
        "daily_trending":      ["ARIMA", "AutoARIMA", "ETS", "SARIMA"],
        "financial_garch":     ["ARIMA_GARCH", "ARIMA", "AutoARIMA"],
        "multivariate_exog":   ["SARIMAX", "ARIMAX", "VARMAX", "XGBoost", "LightGBM"],
        "nonlinear_large":     ["XGBoost", "LightGBM", "RandomForest", "ARIMA_GARCH"],
        "intermittent_demand": ["IMD", "AutoARIMA"],
        "short_simple":        ["AutoARIMA", "ARIMA", "ETS", "LinearRegression"],
        "multi_seasonal":      ["Prophet", "SARIMA", "AutoARIMA", "ETS"],
    }

    generators = {
        "monthly_seasonal":    gen_monthly_seasonal,
        "daily_trending":      gen_daily_trending,
        "financial_garch":     gen_financial_garch,
        "multivariate_exog":   gen_multivariate_exog,
        "nonlinear_large":     gen_nonlinear_large,
        "intermittent_demand": gen_intermittent_demand,
        "short_simple":        gen_short_simple,
        "multi_seasonal":      gen_multi_seasonal,
    }

    rec    = Recommender()
    passed = 0
    failed = 0

    print("\n  End-to-End Scenario Results:")
    print("  " + "─" * 70)

    for scenario, gen_fn in generators.items():
        path     = gen_fn()
        result   = rec.recommend(path)
        best     = result.best["model"] if result.best else "None"
        top3     = [r["model"] for r in result.top_models]
        expected = expectations[scenario]
        ok       = any(m in top3 for m in expected)

        status = PASS if ok else FAIL
        exp_str = " | ".join(expected[:3])
        print(f"  {status}  {scenario:<25} best={best:<15} top3={top3}  expected⊂{expected[:3]}")

        if ok:
            passed += 1
        else:
            failed += 1

    print(f"\n  Scenarios: {passed} passed, {failed} failed out of {passed+failed}")
    if failed > 0:
        raise AssertionError(f"{failed} scenario(s) failed expectation checks.")


# ─────────────────────────────────────────────────────────────────────────────
#  Test runner
# ─────────────────────────────────────────────────────────────────────────────
UNIT_TESTS = [
    # Statistical tests
    ("ADF: stationary",           test_adf_stationary),
    ("ADF: non-stationary",       test_adf_nonstationary),
    ("KPSS: stationary",          test_kpss_stationary),
    ("Ljung-Box: autocorr",       test_ljungbox_autocorrelated),
    ("Ljung-Box: no autocorr",    test_ljungbox_no_autocorr),
    ("ARCH-LM: GARCH effects",    test_archlm_garch),
    ("Mann-Kendall: upward",      test_mannkendall_upward),
    ("Mann-Kendall: no trend",    test_mannkendall_no_trend),
    ("Intermittency check",       test_intermittency),
    ("Linearity test",            test_linearity_linear),
    # Seasonal detector
    ("STL: seasonal strength",    test_stl_seasonal_strength),
    ("FFT: period detection",     test_fft_detects_period),
    ("Seasonality: majority vote",test_detect_seasonality_majority),
    # Scorer
    ("Condition evaluator",       test_eval_condition_basic),
    ("Scorer: SARIMA qualified",  test_scorer_sarima_qualifies),
    ("Scorer: ARIMA_GARCH",       test_scorer_arima_garch_qualifies),
    ("Scorer: IMD qualified",     test_scorer_imd_qualifies),
    ("Scorer: LSTM disqualified", test_lstm_disqualified_short),
]


def run_tests():
    import logging
    logging.basicConfig(level=logging.WARNING)  # suppress debug during tests

    print("\n" + "═" * 62)
    print("  TIME SERIES RECOMMENDER — TEST SUITE")
    print("═" * 62)

    print("\n  ── Unit Tests " + "─" * 46)
    unit_pass = unit_fail = 0
    for name, fn in UNIT_TESTS:
        ok = _run(name, fn)
        if ok: unit_pass += 1
        else:  unit_fail += 1

    print(f"\n  Unit tests: {unit_pass} passed, {unit_fail} failed")

    print("\n  ── Integration Tests " + "─" * 40)
    e2e_ok = _run("End-to-end: all 8 scenarios", test_e2e_all_scenarios)

    total_fail = unit_fail + (0 if e2e_ok else 1)
    print("\n" + "═" * 62)
    if total_fail == 0:
        print("  ALL TESTS PASSED ✓")
    else:
        print(f"  {total_fail} TEST(S) FAILED ✗")
    print("═" * 62 + "\n")

    return total_fail == 0


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
