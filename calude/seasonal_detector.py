"""
extractor/seasonal_detector.py
================================
Seasonality detection via three independent methods:
  1. STL-like decomposition (moving average) — computes trend/seasonal/residual
  2. FFT dominant frequency analysis
  3. ACF peak detection at seasonal lag

Final decision uses majority vote + strength thresholds.
"""

import logging
import numpy as np
from typing import Dict, Any, List, Tuple

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    SEASONAL_STRENGTH_MIN, TREND_STRENGTH_MIN,
    ACF_SEASONAL_MIN_CORR, FFT_PEAK_PROMINENCE, MULTI_SEASONAL_MIN_PEAKS,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Internal utilities
# ─────────────────────────────────────────────────────────────────────────────
def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average with NaN padding at edges."""
    n    = len(x)
    out  = np.full(n, np.nan)
    half = window // 2
    for i in range(half, n - half):
        out[i] = np.mean(x[i - half: i + half + 1])
    return out


def _acf_values(x: np.ndarray, nlags: int) -> np.ndarray:
    n   = len(x)
    xm  = x - x.mean()
    den = np.dot(xm, xm)
    if den == 0:
        return np.zeros(nlags + 1)
    return np.array([np.dot(xm[:n - k], xm[k:]) / den for k in range(nlags + 1)])


# ─────────────────────────────────────────────────────────────────────────────
#  1. STL-like decomposition
# ─────────────────────────────────────────────────────────────────────────────
def stl_decompose(x: np.ndarray, period: int) -> Dict[str, Any]:
    """
    Simplified additive decomposition:
      trend    = centered moving average (window = period)
      seasonal = mean of de-trended values by within-period position
      residual = x - trend - seasonal

    Returns trend, seasonal, residual arrays + strength metrics.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)

    if period < 2 or n < 2 * period:
        logger.debug("STL: insufficient data for period=%d (n=%d)", period, n)
        return {
            "trend":            np.zeros(n),
            "seasonal":         np.zeros(n),
            "residual":         x.copy(),
            "trend_strength":   0.0,
            "seasonal_strength": 0.0,
            "period":           period,
        }

    trend = _moving_average(x, period)

    # De-trend (only where trend is not NaN)
    detrended = x - trend

    # Compute seasonal component: mean per within-period position
    seasonal_means = np.full(period, np.nan)
    for p in range(period):
        vals = detrended[p::period]
        vals = vals[~np.isnan(vals)]
        if len(vals) > 0:
            seasonal_means[p] = np.mean(vals)
    # Remove mean of seasonal component (to ensure it sums to zero)
    seasonal_means -= np.nanmean(seasonal_means)

    # Tile seasonal component
    seasonal = np.array([seasonal_means[i % period] for i in range(n)])

    # Residual
    residual = x - trend - seasonal
    residual = np.where(np.isnan(trend), x - seasonal, residual)

    # Strength measures (Cleveland et al.)
    # Use only interior points where the trend estimate is valid (not NaN at edges)
    valid = ~np.isnan(trend)
    if valid.sum() < period:
        seasonal_strength = 0.0
        trend_strength    = 0.0
    else:
        r_int = residual[valid]
        s_int = seasonal[valid]
        t_int = trend[valid]
        var_resid       = float(np.var(r_int))
        var_seas_resid  = float(np.var(s_int + r_int))
        var_trend_resid = float(np.var(t_int + r_int))
        seasonal_strength = max(0.0, 1 - var_resid / var_seas_resid) if var_seas_resid > 0 else 0.0
        trend_strength    = max(0.0, 1 - var_resid / var_trend_resid) if var_trend_resid > 0 else 0.0

    logger.debug(
        "STL: period=%d, seasonal_strength=%.3f, trend_strength=%.3f",
        period, seasonal_strength, trend_strength,
    )
    return {
        "trend":             trend,
        "seasonal":          seasonal,
        "residual":          residual,
        "trend_strength":    float(trend_strength),
        "seasonal_strength": float(seasonal_strength),
        "period":            period,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  2. FFT-based dominant period detection
# ─────────────────────────────────────────────────────────────────────────────
def fft_seasonality(x: np.ndarray, n_obs: int) -> Dict[str, Any]:
    """
    Find dominant periods using FFT.
    Returns a list of (period, power) tuples sorted by power descending.
    """
    x    = np.asarray(x, dtype=float)
    n    = len(x)
    xm   = x - x.mean()
    fft  = np.fft.rfft(xm)
    power = np.abs(fft) ** 2
    freqs = np.fft.rfftfreq(n)

    # Ignore DC component (freq=0)
    power[0] = 0

    total_power = power.sum()
    if total_power == 0:
        return {"peaks": [], "dominant_period": None, "multi_seasonal": False}

    norm_power = power / total_power

    # Find peaks with prominence above threshold
    peaks = []
    for i in range(1, len(freqs) - 1):
        if norm_power[i] > FFT_PEAK_PROMINENCE:
            if norm_power[i] > norm_power[i - 1] and norm_power[i] > norm_power[i + 1]:
                period = int(round(1.0 / freqs[i])) if freqs[i] > 0 else None
                if period and 2 <= period <= n // 2:
                    peaks.append((period, float(norm_power[i])))

    # Sort by power
    peaks.sort(key=lambda t: t[1], reverse=True)
    dominant = peaks[0][0] if peaks else None
    multi    = len(peaks) >= MULTI_SEASONAL_MIN_PEAKS

    logger.debug("FFT: dominant_period=%s, peaks=%s, multi=%s", dominant, peaks[:4], multi)
    return {
        "peaks":            peaks[:5],
        "dominant_period":  dominant,
        "multi_seasonal":   multi,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  3. ACF peak at seasonal lag
# ─────────────────────────────────────────────────────────────────────────────
def acf_seasonal_check(x: np.ndarray, period: int) -> Dict[str, Any]:
    """
    Check ACF at seasonal lag to confirm seasonality.
    Also return significant lags for ARIMA/SARIMA order guidance.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    max_lag = min(3 * period, n // 3)
    acf = _acf_values(x, max_lag)

    # Bartlett 95% confidence bound
    conf_bound = 1.96 / np.sqrt(n)

    seasonal_acf_val = float(abs(acf[period])) if period <= max_lag else 0.0
    acf_confirms     = seasonal_acf_val >= ACF_SEASONAL_MIN_CORR

    # Significant lags (outside confidence bounds)
    sig_lags = [k for k in range(1, max_lag + 1) if abs(acf[k]) > conf_bound]

    logger.debug("ACF: seasonal_acf[%d]=%.3f, confirms=%s", period, seasonal_acf_val, acf_confirms)
    return {
        "acf_at_seasonal_lag": seasonal_acf_val,
        "acf_confirms":        acf_confirms,
        "significant_lags":    sig_lags,
        "conf_bound":          float(conf_bound),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  4. PACF (for AR order guidance)
# ─────────────────────────────────────────────────────────────────────────────
def pacf_values(x: np.ndarray, nlags: int = 20) -> np.ndarray:
    """Compute PACF via Yule-Walker equations."""
    x  = np.asarray(x, dtype=float)
    n  = len(x)
    nlags = min(nlags, n // 3)
    acf  = _acf_values(x, nlags)
    pacf = np.zeros(nlags + 1)
    pacf[0] = 1.0

    for k in range(1, nlags + 1):
        R = np.array([[acf[abs(i - j)] for j in range(k)] for i in range(k)])
        r = acf[1: k + 1]
        try:
            phi = np.linalg.solve(R, r)
            pacf[k] = phi[-1]
        except np.linalg.LinAlgError:
            pacf[k] = 0.0

    return pacf


# ─────────────────────────────────────────────────────────────────────────────
#  5. Majority-vote final seasonality decision
# ─────────────────────────────────────────────────────────────────────────────
def detect_seasonality(x: np.ndarray, period: int) -> Dict[str, Any]:
    """
    Run all three seasonality checks and combine by majority vote.

    Returns
    -------
    {
        seasonal            : bool,
        seasonal_strength   : float,
        period              : int,
        multi_seasonal      : bool,
        evidence            : {...}   # raw results from each method
    }
    """
    stl  = stl_decompose(x, period)
    fft  = fft_seasonality(x, len(x))
    acf_ = acf_seasonal_check(x, period)

    stl_weak   = stl["seasonal_strength"] >= SEASONAL_STRENGTH_MIN
    stl_strong = stl["seasonal_strength"] >= 0.80   # very high STL → counts as 2 votes
    fft_ok     = fft["dominant_period"] is not None and abs(fft["dominant_period"] - period) <= max(1, period * 0.15)
    acf_ok     = acf_["acf_confirms"]

    # Vote logic:
    #  - STL alone (weak)      = 1 vote
    #  - STL strong (>=0.80)   = 2 votes (reliable even with short series / few cycles)
    #  - FFT peak at period    = 1 vote
    #  - ACF at seasonal lag   = 1 vote
    # Threshold: need >= 2 votes to call seasonal
    votes      = [stl_weak, stl_strong, fft_ok, acf_ok]
    vote_count = sum(votes)
    seasonal   = vote_count >= 2

    # For multi-seasonality, combine FFT and STL signals
    multi_seasonal = fft["multi_seasonal"] and seasonal

    logger.info(
        "Seasonality: period=%d | STL=%.2f | FFT=%s | ACF=%.2f | votes=%d/3 → seasonal=%s",
        period,
        stl["seasonal_strength"],
        fft["dominant_period"],
        acf_["acf_at_seasonal_lag"],
        vote_count,
        seasonal,
    )

    return {
        "seasonal":          seasonal,
        "seasonal_strength": stl["seasonal_strength"],
        "trend_strength":    stl["trend_strength"],
        "period":            period,
        "multi_seasonal":    multi_seasonal,
        "vote_count":        vote_count,
        "evidence": {
            "stl":  stl,
            "fft":  fft,
            "acf":  acf_,
        },
    }