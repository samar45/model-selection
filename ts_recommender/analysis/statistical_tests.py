"""
Statistical tests for time series characterisation.

Tests
-----
  ADF            → stationarity (unit-root)
  KPSS           → stationarity (complementary)
  Ljung-Box      → autocorrelation
  ARCH-LM        → volatility clustering (with AR pre-filtering)
  Mann-Kendall   → monotonic trend
  Jarque-Bera    → residual normality
  Linearity      → linear vs quadratic F-test
  Intermittency  → zero-inflation check
"""
import logging
import numpy as np
import scipy.stats as stats
from typing import Dict, Any

from statsmodels.tsa.stattools import adfuller, kpss

from ..config import (
    ADF_PVALUE, KPSS_PVALUE, LJUNGBOX_PVALUE, ARCHLM_PVALUE,
    MANNKENDALL_PVALUE, NORMALITY_PVALUE, INTERMITTENT_ZERO_RATIO,
)

logger = logging.getLogger(__name__)
TestResult = Dict[str, Any]


# ─────────────────────────────────────────────────────────────────────────────
#  Internal utilities
# ─────────────────────────────────────────────────────────────────────────────
def _acf_values(x: np.ndarray, nlags: int) -> np.ndarray:
    n  = len(x)
    xm = x - x.mean()
    den = np.dot(xm, xm)
    if den == 0:
        return np.zeros(nlags + 1)
    return np.array([np.dot(xm[:n - k], xm[k:]) / den for k in range(nlags + 1)])


def _ols(y: np.ndarray, X: np.ndarray):
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coeffs
    resid  = y - fitted
    return coeffs, resid, fitted


def _has_deterministic_trend(x: np.ndarray, alpha: float = 0.05) -> bool:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 10:
        return False
    t = np.arange(n)
    X = np.column_stack([np.ones(n), t])
    beta  = np.linalg.pinv(X.T @ X) @ X.T @ x
    resid = x - X @ beta
    s2    = np.sum(resid ** 2) / max(n - 2, 1)
    cov   = s2 * np.linalg.pinv(X.T @ X)
    se    = np.sqrt(np.abs(cov[1, 1]))
    return False if se == 0 else abs(beta[1] / se) > 1.96


# ─────────────────────────────────────────────────────────────────────────────
#  1. ADF — Augmented Dickey-Fuller
# ─────────────────────────────────────────────────────────────────────────────
def adf_test(x: np.ndarray, max_lags: int = None) -> TestResult:
    """H0: unit root. p < α → stationary."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if max_lags is None:
        max_lags = max(1, int(12 * (n / 100) ** 0.25))

    regression_type = "ct" if _has_deterministic_trend(x) else "c"
    try:
        result     = adfuller(x, maxlag=max_lags, regression=regression_type, autolag="AIC")
        t_stat     = float(result[0])
        p_value    = float(result[1])
        lags_used  = int(result[2])
        stationary = p_value < ADF_PVALUE

        logger.debug("ADF (%s): t=%.4f, p=%.6f, lags=%d, stationary=%s",
                     regression_type, t_stat, p_value, lags_used, stationary)
        return {
            "test":            "ADF",
            "statistic":       t_stat,
            "p_value_approx":  p_value,
            "lags_used":       lags_used,
            "stationary":      stationary,
            "interpretation":  "Stationary" if stationary else "Non-stationary (unit root likely)",
        }
    except Exception:
        logger.exception("ADF test failed")
        raise


# ─────────────────────────────────────────────────────────────────────────────
#  2. KPSS
# ─────────────────────────────────────────────────────────────────────────────
def kpss_test(x: np.ndarray) -> TestResult:
    """H0: stationary. p < α → non-stationary."""
    x = np.asarray(x, dtype=float)
    regression_type = "ct" if _has_deterministic_trend(x) else "c"
    try:
        result         = kpss(x, regression=regression_type, nlags="auto")
        stat           = float(result[0])
        p_value        = float(result[1])
        non_stationary = p_value < KPSS_PVALUE

        logger.debug("KPSS (%s): stat=%.4f, p=%.6f, non_stationary=%s",
                     regression_type, stat, p_value, non_stationary)
        return {
            "test":            "KPSS",
            "statistic":       stat,
            "p_value":         p_value,
            "non_stationary":  non_stationary,
            "interpretation":  "Non-stationary" if non_stationary else "Stationary",
        }
    except Exception:
        logger.exception("KPSS test failed")
        raise


# ─────────────────────────────────────────────────────────────────────────────
#  3. Combined stationarity decision (ADF + KPSS)
# ─────────────────────────────────────────────────────────────────────────────
def combined_stationarity(adf: TestResult, kpss_result: TestResult) -> Dict[str, Any]:
    """
    Classic 4-case table:
      ADF stat  + KPSS stat     → stationary
      ADF stat  + KPSS non-stat → trend_stationary
      ADF non   + KPSS stat     → difference_stationary
      ADF non   + KPSS non-stat → non_stationary
    """
    adf_stat  = adf["stationary"]
    kpss_nst  = kpss_result["non_stationary"]

    if adf_stat and not kpss_nst:
        label = "stationary"
    elif adf_stat and kpss_nst:
        label = "trend_stationary"
    elif not adf_stat and not kpss_nst:
        label = "difference_stationary"
    else:
        label = "non_stationary"

    logger.debug("Stationarity combined: %s", label)
    return {"status": label, "adf": adf, "kpss": kpss_result}


# ─────────────────────────────────────────────────────────────────────────────
#  4. Ljung-Box autocorrelation test
# ─────────────────────────────────────────────────────────────────────────────
def ljungbox_test(x: np.ndarray, lags: int = None) -> TestResult:
    """H0: no autocorrelation. p < α → autocorrelated."""
    x    = np.asarray(x, dtype=float)
    n    = len(x)
    lags = lags or min(20, n // 5)
    acf  = _acf_values(x, lags)
    Q    = n * (n + 2) * np.sum(acf[1:lags + 1] ** 2 / np.arange(n - 1, n - lags - 1, -1))
    p_value       = float(1 - stats.chi2.cdf(Q, df=lags))
    autocorrelated = p_value < LJUNGBOX_PVALUE

    logger.debug("Ljung-Box: Q=%.4f, p=%.4f, lags=%d, autocorr=%s",
                 Q, p_value, lags, autocorrelated)
    return {
        "test":           "Ljung-Box",
        "statistic":      Q,
        "p_value":        p_value,
        "lags":           lags,
        "autocorrelated": autocorrelated,
        "interpretation": "Autocorrelated" if autocorrelated else "No significant autocorrelation",
    }


# ─────────────────────────────────────────────────────────────────────────────
#  5. ARCH-LM (Engle) with AR pre-filtering + dual-condition gate
# ─────────────────────────────────────────────────────────────────────────────
def _ar_innovation_residuals(x: np.ndarray, max_order: int = 10) -> np.ndarray:
    """Fit AIC-selected AR(p) and return innovation residuals."""
    n         = len(x)
    best_aic  = np.inf
    best_resid = x - x.mean()

    for p in range(1, min(max_order + 1, max(2, n // 5))):
        y_   = x[p:]
        cols = [x[p - j - 1: n - j - 1] for j in range(p)]
        cols.append(np.ones(len(y_)))
        X_   = np.column_stack(cols)
        try:
            _, resid, _ = _ols(y_, X_)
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
    ARCH effects require BOTH:
      (1) LM p-value < threshold
      (2) squared-residual ACF at lag 1 is significant
    Running on AR innovation residuals prevents false positives from plain AR structure.
    """
    x    = np.asarray(x, dtype=float)
    n    = len(x)
    lags = min(lags, max(1, n // 6))

    innov = _ar_innovation_residuals(x, max_order=10)
    n_eff = len(innov)

    if n_eff <= lags + 1:
        logger.debug("ARCH-LM: insufficient effective observations (n_eff=%d)", n_eff)
        return {
            "test": "ARCH-LM", "statistic": 0.0, "p_value": 1.0,
            "sq_acf1": 0.0, "acf1_sig": False, "lags": lags,
            "arch_effects": False,
            "interpretation": "Insufficient data for ARCH-LM",
        }

    sq     = innov ** 2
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

    sq_m    = sq - sq.mean()
    denom   = np.dot(sq_m, sq_m)
    sq_acf1 = float(np.dot(sq_m[:-1], sq_m[1:]) / denom) if denom > 0 else 0.0
    conf    = 1.96 / np.sqrt(max(1, n_eff))
    acf1_sig = abs(sq_acf1) > conf

    arch_effects = (p_value < ARCHLM_PVALUE) and acf1_sig

    logger.debug("ARCH-LM: LM=%.4f, p=%.4f, sq_acf1=%.4f, arch=%s",
                 lm_stat, p_value, sq_acf1, arch_effects)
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


# ─────────────────────────────────────────────────────────────────────────────
#  6. Mann-Kendall trend test
# ─────────────────────────────────────────────────────────────────────────────
def mannkendall_test(x: np.ndarray) -> TestResult:
    """H0: no monotonic trend. p < α → trend present."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    s = 0
    for i in range(n - 1):
        s += np.sum(np.sign(x[i + 1:] - x[i]))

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
    max_s     = n * (n - 1) / 2.0
    strength  = abs(s) / max_s if max_s > 0 else 0.0

    logger.debug("Mann-Kendall: z=%.4f, p=%.4f, trend=%s (str=%.3f)",
                 z, p_value, trend_dir, strength)
    return {
        "test":          "Mann-Kendall",
        "statistic":     z,
        "p_value":       p_value,
        "trend":         has_trend,
        "direction":     trend_dir,
        "strength":      strength,
        "interpretation": f"{'Significant' if has_trend else 'No'} {trend_dir} trend",
    }


# ─────────────────────────────────────────────────────────────────────────────
#  7. Jarque-Bera normality test
# ─────────────────────────────────────────────────────────────────────────────
def jarquebera_test(x: np.ndarray) -> TestResult:
    """H0: normal distribution. p < α → non-normal."""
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


# ─────────────────────────────────────────────────────────────────────────────
#  8. Linearity test — nested F-test (linear vs quadratic)
# ─────────────────────────────────────────────────────────────────────────────
def linearity_test(x: np.ndarray) -> TestResult:
    """
    F-test: does a quadratic term significantly improve fit over linear?
    p < 0.05 → reject linearity.
    """
    y = np.asarray(x, dtype=float)
    n = len(y)
    t = np.arange(n, dtype=float)

    X_lin  = np.column_stack([np.ones(n), t])
    _, resid_lin, _  = _ols(y, X_lin)
    rss_lin = np.sum(resid_lin ** 2)

    X_quad = np.column_stack([np.ones(n), t, t ** 2])
    _, resid_quad, _ = _ols(y, X_quad)
    rss_quad = np.sum(resid_quad ** 2)

    df1 = 1
    df2 = max(1, n - 3)
    num = (rss_lin - rss_quad) / df1
    den = (rss_quad / df2) if rss_quad > 0 else 1e-12
    F   = num / den if den > 0 else 0.0
    p_value  = float(1 - stats.f.cdf(F, df1, df2))
    is_linear = p_value >= 0.05

    logger.debug("Linearity F-test: F=%.4f, p=%.4f, is_linear=%s", F, p_value, is_linear)
    return {
        "test":          "Quadratic F-test",
        "statistic":     F,
        "p_value":       p_value,
        "is_linear":     is_linear,
        "interpretation": "Linear" if is_linear else "Non-linear (quadratic signal detected)",
    }


# ─────────────────────────────────────────────────────────────────────────────
#  9. Intermittency check
# ─────────────────────────────────────────────────────────────────────────────
def intermittency_test(x: np.ndarray) -> TestResult:
    """Flag series with high zero proportion as intermittent demand."""
    x = np.asarray(x, dtype=float)
    zero_ratio   = float(np.mean(x == 0))
    intermittent = zero_ratio >= INTERMITTENT_ZERO_RATIO

    logger.debug("Intermittency: zero_ratio=%.3f, intermittent=%s", zero_ratio, intermittent)
    return {
        "test":         "Intermittency",
        "zero_ratio":   zero_ratio,
        "intermittent": intermittent,
        "interpretation": f"{zero_ratio:.1%} zeros — {'intermittent' if intermittent else 'non-intermittent'}",
    }
