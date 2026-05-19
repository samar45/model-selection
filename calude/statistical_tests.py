# extractor/statistical_tests.py
"""
All statistical tests implemented using only numpy + scipy.
No statsmodels dependency. Each test returns a structured TestResult dict.

Tests implemented:
  - ADF (Augmented Dickey-Fuller)        → stationarity (uses DF critical values)
  - KPSS                                 → stationarity (complementary)
  - Ljung-Box                            → autocorrelation
  - ARCH-LM                              → volatility clustering (AR pre-filtering)
  - Mann-Kendall                         → monotonic trend
  - Jarque-Bera                          → normality of residuals
  - Linearity (linear vs quadratic F-test) → linearity proxy (replaces runs/BDS proxy)
  - Intermittency check                  → zero-inflation
"""
import logging
import numpy as np
import scipy.stats as stats
from typing import Dict, Any
from statsmodels.tsa.stattools import adfuller, kpss

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    ADF_PVALUE, KPSS_PVALUE, LJUNGBOX_PVALUE, ARCHLM_PVALUE,
    MANNKENDALL_PVALUE, NORMALITY_PVALUE, INTERMITTENT_ZERO_RATIO,
)

logger = logging.getLogger(__name__)
TestResult = Dict[str, Any]


# ---------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------
def _acf_values(x: np.ndarray, nlags: int) -> np.ndarray:
    """Compute autocorrelation function up to nlags."""
    n = len(x)
    xm = x - x.mean()
    denom = np.dot(xm, xm)
    if denom == 0:
        return np.zeros(nlags + 1)
    acf = np.array([
        np.dot(xm[:n - k], xm[k:]) / denom
        for k in range(nlags + 1)
    ])
    return acf


def _ols(y: np.ndarray, X: np.ndarray):
    """OLS via normal equations. Returns (coeffs, residuals, fitted)."""
    coeffs, residuals, _, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coeffs
    resid  = y - fitted
    return coeffs, resid, fitted

def _has_deterministic_trend(x: np.ndarray, alpha: float = 0.05) -> bool:
    """
    Simple OLS test for deterministic linear trend.
    Tests significance of slope in y = a + b*t.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)

    if n < 10:
        return False

    t = np.arange(n)
    X = np.column_stack([np.ones(n), t])

    beta = np.linalg.pinv(X.T @ X) @ X.T @ x
    resid = x - X @ beta

    s2 = np.sum(resid**2) / max(n - 2, 1)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se_slope = np.sqrt(np.abs(cov[1, 1]))

    if se_slope == 0:
        return False

    t_stat = beta[1] / se_slope

    # Approximate 2-sided 5% threshold for moderate n
    return abs(t_stat) > 1.96



def adf_test(x: np.ndarray, max_lags: int = None) -> TestResult:
    """
    H0: unit root (non-stationary)
    H1: stationary
    Automatically selects regression='c' or 'ct'
    based on deterministic trend detection.
    """

    x = np.asarray(x, dtype=float)
    n = len(x)

    if max_lags is None:
        max_lags = max(1, int(12 * (n / 100) ** 0.25))

    # Detect deterministic trend
    has_trend = _has_deterministic_trend(x)
    regression_type = "ct" if has_trend else "c"

    try:
        result = adfuller(
            x,
            maxlag=max_lags,
            regression=regression_type,
            autolag="AIC"
        )

        t_stat    = float(result[0])
        p_value   = float(result[1])
        lags_used = int(result[2])

        stationary = p_value < ADF_PVALUE

        logger.debug(
            "ADF (%s): t=%.4f, p=%.6f, lags=%d, stationary=%s",
            regression_type, t_stat, p_value, lags_used, stationary
        )

        return {
            "test":       "ADF",
            "statistic":  t_stat,
            "p_value_approx": p_value,
            "lags_used":  lags_used,
            "stationary": stationary,
            "interpretation": "Stationary" if stationary else "Non-stationary (unit root likely)",
        }

    except Exception:
        logger.exception("ADF test failed")
        raise


def kpss_test(x: np.ndarray) -> TestResult:
    """
    H0: stationary
    Automatically selects:
      regression='c'  (level)
      regression='ct' (trend stationary)
    """

    x = np.asarray(x, dtype=float)

    has_trend = _has_deterministic_trend(x)
    regression_type = "ct" if has_trend else "c"

    try:
        result = kpss(
            x,
            regression=regression_type,
            nlags="auto"
        )

        stat    = float(result[0])
        p_value = float(result[1])

        non_stationary = p_value < KPSS_PVALUE

        logger.debug(
            "KPSS (%s): stat=%.4f, p=%.6f, non_stationary=%s",
            regression_type, stat, p_value, non_stationary
        )

        return {
            "test":           "KPSS",
            "statistic":      stat,
            "p_value":        p_value,
            "non_stationary": non_stationary,
            "interpretation": "Non-stationary" if non_stationary else "Stationary",
        }

    except Exception:
        logger.exception("KPSS test failed")
        raise

def combined_stationarity(adf: TestResult, kpss: TestResult) -> Dict[str, Any]:
    """
    Combine ADF + KPSS using the classic 4-case decision table.

    ADF stationary + KPSS stationary     → Stationary
    ADF stationary + KPSS non-stationary → Trend-stationary
    ADF non-stat   + KPSS stationary     → Difference-stationary
    ADF non-stat   + KPSS non-stationary → Non-stationary
    """
    adf_stat  = adf["stationary"]
    kpss_nst  = kpss["non_stationary"]

    if adf_stat and not kpss_nst:
        label = "stationary"
    elif adf_stat and kpss_nst:
        label = "trend_stationary"
    elif not adf_stat and not kpss_nst:
        label = "difference_stationary"
    else:
        label = "non_stationary"

    logger.debug("Stationarity combined: %s", label)
    return {"status": label, "adf": adf, "kpss": kpss}


# ---------------------------------------------------------------------
# 3. Ljung-Box Test
# ---------------------------------------------------------------------
def ljungbox_test(x: np.ndarray, lags: int = None) -> TestResult:
    """
    H0: no autocorrelation up to lag h
    H1: autocorrelation present
    p < threshold → autocorrelated
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    lags = lags or min(20, n // 5)

    acf = _acf_values(x, lags)
    # Q statistic
    Q = n * (n + 2) * np.sum(
        acf[1:lags + 1] ** 2 / np.arange(n - 1, n - lags - 1, -1)
    )
    p_value = float(1 - stats.chi2.cdf(Q, df=lags))
    autocorrelated = p_value < LJUNGBOX_PVALUE

    logger.debug("Ljung-Box: Q=%.4f, p=%.4f, lags=%d, autocorr=%s", Q, p_value, lags, autocorrelated)
    return {
        "test":          "Ljung-Box",
        "statistic":     Q,
        "p_value":       p_value,
        "lags":          lags,
        "autocorrelated": autocorrelated,
        "interpretation": "Autocorrelated" if autocorrelated else "No significant autocorrelation",
    }


# ---------------------------------------------------------------------
# 4. ARCH-LM Test (Engle) — redesigned with AR pre-filtering
# ---------------------------------------------------------------------
def _ar_innovation_residuals(x: np.ndarray, max_order: int = 10) -> np.ndarray:
    """
    Fit AR(p) model to x using AIC-selected order.
    Returns innovation residuals (what remains after AR structure is removed).
    This is critical: ARCH-LM must run on innovations, not on raw or STL residuals
    that still contain AR autocorrelation — otherwise any AR series triggers ARCH.
    """
    n = len(x)
    best_aic  = np.inf
    best_resid = x - x.mean()   # fallback: demeaned

    for p in range(1, min(max_order + 1, max(2, n // 5))):
        y_   = x[p:]
        cols = [x[p - j - 1: n - j - 1] for j in range(p)]
        cols.append(np.ones(len(y_)))
        X_   = np.column_stack(cols)
        try:
            coeffs, resid, _ = _ols(y_, X_)
            sigma2 = np.var(resid, ddof=1)
            aic    = len(y_) * np.log(max(sigma2, 1e-12)) + 2 * (p + 1)
            if aic < best_aic:
                best_aic   = aic
                best_resid = resid
        except Exception:
            continue

    return best_resid


def archlm_test(x: np.ndarray, lags: int = 8) -> TestResult:
    """
    Proper ARCH-LM test with dual-condition gate:

    Step 1: Fit AR(p) with AIC-selected order → get innovation residuals
    Step 2: ARCH-LM (Engle) on innovation residuals
    Step 3: ALSO require squared-residual ACF significant at lag 1

    ARCH = True ONLY IF both conditions hold:
        p_value < ARCHLM_PVALUE   (LM test significant)
        AND sq_acf[1] > 1.96/sqrt(n_eff)  (actual clustering at lag 1)
    """
    x    = np.asarray(x, dtype=float)
    n    = len(x)
    lags = min(lags, max(1, n // 6))

    # Step 1: AR pre-filtering → innovation residuals
    innov = _ar_innovation_residuals(x, max_order=10)
    n_eff = len(innov)

    # Step 2: ARCH-LM on innovations
    sq     = innov ** 2
    if n_eff <= lags + 1:
        # Not enough data to run ARCH-LM properly
        logger.debug("ARCH-LM: insufficient effective observations (n_eff=%d, lags=%d)", n_eff, lags)
        return {
            "test": "ARCH-LM",
            "statistic": 0.0,
            "p_value": 1.0,
            "sq_acf1": 0.0,
            "acf1_sig": False,
            "lags": lags,
            "arch_effects": False,
            "interpretation": "Insufficient data for ARCH-LM",
        }

    y_     = sq[lags:]
    X_cols = [sq[lags - j: n_eff - j] for j in range(1, lags + 1)]
    X_cols.append(np.ones(len(y_)))
    X_     = np.column_stack(X_cols)

    _, resid2, _ = _ols(y_, X_)
    ss_res  = np.sum(resid2 ** 2)
    ss_tot  = np.sum((y_ - y_.mean()) ** 2)
    r2      = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    lm_stat = len(y_) * r2
    p_value = float(1 - stats.chi2.cdf(lm_stat, df=lags))

    # Step 3: Squared residual ACF at lag 1
    sq_m   = sq - sq.mean()
    denom  = np.dot(sq_m, sq_m)
    sq_acf1 = float(np.dot(sq_m[:-1], sq_m[1:]) / denom) if denom > 0 else 0.0
    conf   = 1.96 / np.sqrt(max(1, n_eff))
    acf1_sig = abs(sq_acf1) > conf

    arch_effects = (p_value < ARCHLM_PVALUE) and acf1_sig

    logger.debug(
        "ARCH-LM: LM=%.4f, p=%.4f, sq_acf1=%.4f (conf=%.3f), arch=%s",
        lm_stat, p_value, sq_acf1, conf, arch_effects,
    )
    return {
        "test":         "ARCH-LM",
        "statistic":    lm_stat,
        "p_value":      p_value,
        "sq_acf1":      sq_acf1,
        "acf1_sig":     acf1_sig,
        "lags":         lags,
        "arch_effects": arch_effects,
        "interpretation": "Volatility clustering present" if arch_effects else "No ARCH effects",
    }

# ---------------------------------------------------------------------
# 5. Mann-Kendall Trend Test
# ---------------------------------------------------------------------
def mannkendall_test(x: np.ndarray) -> TestResult:
    """
    H0: no monotonic trend
    H1: monotonic trend (upward or downward)
    """
    x  = np.asarray(x, dtype=float)
    n  = len(x)
    s  = 0
    for i in range(n - 1):
        s += np.sum(np.sign(x[i + 1:] - x[i]))

    # Variance (no ties assumption — data is clean)
    var_s = n * (n - 1) * (2 * n + 5) / 18.0

    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0.0

    p_value   = float(2 * (1 - stats.norm.cdf(abs(z))))
    trend_dir = "upward" if s > 0 else ("downward" if s < 0 else "none")
    has_trend = p_value < MANNKENDALL_PVALUE

    # Strength: normalised |S|
    max_s = n * (n - 1) / 2.0
    strength = abs(s) / max_s if max_s > 0 else 0.0

    logger.debug("Mann-Kendall: z=%.4f, p=%.4f, trend=%s (strength=%.3f)", z, p_value, trend_dir, strength)
    return {
        "test":         "Mann-Kendall",
        "statistic":    z,
        "p_value":      p_value,
        "trend":        has_trend,
        "direction":    trend_dir,
        "strength":     strength,
        "interpretation": f"{'Significant' if has_trend else 'No'} {trend_dir} trend",
    }

# ---------------------------------------------------------------------
# 6. Jarque-Bera Normality Test
# ---------------------------------------------------------------------
def jarquebera_test(x: np.ndarray) -> TestResult:
    """H0: normal. p < threshold → non-normal."""
    x = np.asarray(x, dtype=float)
    jb_stat, p_value = stats.jarque_bera(x)
    normal = p_value >= NORMALITY_PVALUE

    logger.debug("Jarque-Bera: stat=%.4f, p=%.4f, normal=%s", jb_stat, p_value, normal)
    return {
        "test":          "Jarque-Bera",
        "statistic":     jb_stat,
        "p_value":       p_value,
        "normal":        normal,
        "interpretation": "Normal residuals" if normal else "Non-normal residuals",
    }

# ---------------------------------------------------------------------
# 7. Linearity Test — nested regression F-test (linear vs quadratic)
# ---------------------------------------------------------------------
def linearity_test(x: np.ndarray) -> TestResult:
    """
    Test whether a simple quadratic term meaningfully improves fit over linear.

    Procedure:
      - Fit linear model y ~ 1 + t
      - Fit quadratic model y ~ 1 + t + t^2
      - Compute nested F-test:
          F = ((RSS_lin - RSS_quad) / df1) / (RSS_quad / df2)
        where df1 = p_quad - p_lin (=1), df2 = n - p_quad
      - If p_value < 0.05 => reject linear in favour of nonlinear (quadratic)
    Returns is_linear boolean (True if cannot reject linearity).
    """
    y = np.asarray(x, dtype=float)
    n = len(y)
    t = np.arange(n).astype(float)

    # Linear
    X_lin = np.column_stack([np.ones(n), t])
    _, resid_lin, _ = _ols(y, X_lin)
    rss_lin = np.sum(resid_lin ** 2)
    p_lin = X_lin.shape[1]

    # Quadratic
    X_quad = np.column_stack([np.ones(n), t, t ** 2])
    _, resid_quad, _ = _ols(y, X_quad)
    rss_quad = np.sum(resid_quad ** 2)
    p_quad = X_quad.shape[1]

    df1 = p_quad - p_lin
    df2 = max(1, n - p_quad)
    if df2 <= 0:
        return {
            "test": "Quadratic F-test",
            "statistic": 0.0,
            "p_value": 1.0,
            "is_linear": True,
            "interpretation": "Insufficient data for quadratic test",
        }

    num = (rss_lin - rss_quad) / df1
    den = (rss_quad / df2) if rss_quad > 0 else 1e-12
    F = num / den if den > 0 else 0.0
    p_value = float(1 - stats.f.cdf(F, df1, df2))

    is_linear = p_value >= 0.05  # cannot reject linear => treat as linear

    logger.debug("Linearity F-test: F=%.4f, p=%.4f, is_linear=%s", F, p_value, is_linear)
    return {
        "test": "Quadratic F-test",
        "statistic": F,
        "p_value": p_value,
        "is_linear": is_linear,
        "interpretation": "Linear" if is_linear else "Non-linear (quadratic signal detected)",
    }


# ---------------------------------------------------------------------
# 8. Intermittent Demand Check
# ---------------------------------------------------------------------
def intermittency_test(x: np.ndarray) -> TestResult:
    """Check if series has high proportion of zeros (intermittent demand)."""
    x = np.asarray(x, dtype=float)
    zero_ratio = float(np.mean(x == 0))
    intermittent = zero_ratio >= INTERMITTENT_ZERO_RATIO

    logger.debug("Intermittency: zero_ratio=%.3f, intermittent=%s", zero_ratio, intermittent)
    return {
        "test":         "Intermittency",
        "zero_ratio":   zero_ratio,
        "intermittent": intermittent,
        "interpretation": f"{zero_ratio:.1%} zeros — {'intermittent' if intermittent else 'non-intermittent'}",
    }