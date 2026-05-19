"""
extractor/fingerprint.py
=========================
Orchestrates all statistical tests and seasonality detection
to produce a single, structured "fingerprint" dict for the data.

This fingerprint is the only thing the Recommendation Engine sees —
clean separation between analysis and scoring.
"""

import logging
import numpy as np
from typing import Dict, Any

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import TREND_STRENGTH_MIN
from statistical_tests import (
    adf_test, kpss_test, combined_stationarity,
    ljungbox_test, archlm_test, mannkendall_test,
    jarquebera_test, linearity_test, intermittency_test,
)
from seasonal_detector import detect_seasonality, pacf_values, _acf_values
from data_loader import ParsedData

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
class FingerprintExtractor:
    """
    Runs all characterisation tests on a ParsedData object.

    Usage
    -----
    fp = FingerprintExtractor().extract(parsed_data)
    """

    def extract(self, data: ParsedData) -> Dict[str, Any]:
        """
        Returns
        -------
        A fingerprint dict with every characteristic the scorer needs.
        All raw test results are nested under 'raw_tests' for auditability.
        """
        x       = data.target.to_numpy(dtype=float)
        n       = data.n_obs
        period  = data.inferred_period
        freq    = data.frequency

        logger.info("=" * 60)
        logger.info("Starting fingerprint extraction | n=%d | freq=%s | period=%d", n, freq, period)
        logger.info("=" * 60)

        # ── 1. Stationarity ──────────────────────────────────────────────
        adf  = adf_test(x)
        kpss = kpss_test(x)
        stat = combined_stationarity(adf, kpss)

        # ── 2. Trend ─────────────────────────────────────────────────────
        mk = mannkendall_test(x)

        # ── 3. Seasonality ───────────────────────────────────────────────
        seas = detect_seasonality(x, period)

        # ── Extract STL residuals for downstream tests ────────────────────
        # Running ARCH-LM / linearity / autocorr on the RAW series causes
        # false positives: a trending or seasonal series looks heteroscedastic
        # by design. We must remove deterministic structure first.
        stl_resid  = seas["evidence"]["stl"]["residual"]
        valid_mask = ~np.isnan(stl_resid)
        x_resid    = stl_resid[valid_mask] if valid_mask.sum() > 20 else x

        # ── 4. Autocorrelation ───────────────────────────────────────────
        lb = ljungbox_test(x_resid)

        # ── 5. Volatility ────────────────────────────────────────────────
        # CRITICAL: test on residuals NOT raw series.
        # Trend alone causes heteroscedasticity → always flags arch_effects=True (wrong).
        arch = archlm_test(x_resid)

        # ── 6. Normality ─────────────────────────────────────────────────
        jb = jarquebera_test(x_resid)

        # ── 7. Linearity ─────────────────────────────────────────────────
        lin = linearity_test(x_resid)

        # ── 8. Intermittency ─────────────────────────────────────────────
        imd = intermittency_test(x)

        # ── Override: intermittent series always have variance spikes ─────
        # Running ARCH-LM on zero-inflated residuals always returns True.
        # IMD data is handled by a dedicated model; suppress the false flag.
        if imd["intermittent"]:
            arch = {**arch, "arch_effects": False,
                    "interpretation": "Suppressed (intermittent demand series)"}

        # ── 9. ACF / PACF significant lags (for config hints) ────────────
        max_lag = min(40, n // 3)
        acf_arr  = _acf_values(x, max_lag)
        pacf_arr = pacf_values(x, nlags=max_lag)
        conf     = 1.96 / np.sqrt(n)
        sig_acf  = [k for k in range(1, max_lag + 1) if abs(acf_arr[k]) > conf]
        sig_pacf = [k for k in range(1, max_lag + 1) if abs(pacf_arr[k]) > conf]
        suggested_p = sig_pacf[0] if sig_pacf else 0
        suggested_q = sig_acf[0]  if sig_acf  else 0

        # ── Build fingerprint ─────────────────────────────────────────────
        fp: Dict[str, Any] = {
            # Core flags used by scorer
            "stationary":           stat["status"] == "stationary",
            "stationarity_status":  stat["status"],
            "trend":                mk["trend"],
            "trend_direction":      mk["direction"],
            "trend_strength":       mk["strength"],
            "seasonal":             seas["seasonal"],
            "seasonality_period":   period,
            "seasonality_strength": seas["seasonal_strength"],
            "trend_component_strength": seas["trend_strength"],
            "multi_seasonal":       seas["multi_seasonal"],
            "autocorrelated":       lb["autocorrelated"],
            "arch_effects":         arch["arch_effects"],
            "normal_residuals":     jb["normal"],
            "is_linear":            lin["is_linear"],
            "intermittent":         imd["intermittent"],
            "intermittent_zero_ratio": imd["zero_ratio"],
            "has_exog":             data.is_multivariate,
            "is_multivariate":      data.is_multivariate,
            "exog_cols":            data.exog_cols,
            "series_length":        data.series_length_label,
            "n_obs":                n,
            "frequency":            freq,

            # Config hints (for output report)
            "config_hints": {
                "suggested_p":    suggested_p,
                "suggested_q":    suggested_q,
                "seasonal_period": period,
                "sig_acf_lags":   sig_acf[:10],
                "sig_pacf_lags":  sig_pacf[:10],
                "needs_differencing": stat["status"] in ("non_stationary", "difference_stationary"),
            },

            # Full raw test results (for transparency / logging)
            "raw_tests": {
                "adf":           adf,
                "kpss":          kpss,
                "stationarity":  stat,
                "mann_kendall":  mk,
                "seasonality":   seas,
                "ljung_box":     lb,
                "arch_lm":       arch,
                "jarque_bera":   jb,
                "linearity":     lin,
                "intermittency": imd,
            },
        }

        self._log_summary(fp)
        return fp

    # ── private ───────────────────────────────────────────────────────────
    @staticmethod
    def _log_summary(fp: Dict[str, Any]):
        logger.info("─" * 50)
        logger.info("FINGERPRINT SUMMARY")
        logger.info("─" * 50)
        flags = [
            ("Stationary",       fp["stationary"],       f"({fp['stationarity_status']})"),
            ("Trend",            fp["trend"],             f"({fp['trend_direction']}, strength={fp['trend_strength']:.2f})"),
            ("Seasonal",         fp["seasonal"],          f"(period={fp['seasonality_period']}, strength={fp['seasonality_strength']:.2f})"),
            ("Multi-seasonal",   fp["multi_seasonal"],    ""),
            ("Autocorrelated",   fp["autocorrelated"],    ""),
            ("ARCH effects",     fp["arch_effects"],      ""),
            ("Linear",           fp["is_linear"],         ""),
            ("Intermittent",     fp["intermittent"],      f"(zero_ratio={fp['intermittent_zero_ratio']:.2f})"),
            ("Has Exogenous",    fp["has_exog"],          f"({fp['exog_cols']})"),
            ("Series length",    fp["series_length"],     f"(n={fp['n_obs']})"),
        ]
        for label, val, note in flags:
            tick = "✓" if val else "✗"
            logger.info("  [%s] %-20s %s", tick, label, note)
        logger.info("─" * 50)