"""
Part 1 orchestrator: runs all statistical tests on a ParsedData object
and returns a typed AnalysisReport.

Pipeline
--------
  DataLoader → ParsedData → Analyzer.analyze() → AnalysisReport
"""
import logging
import numpy as np
from typing import Any, Dict

from ..config import TREND_STRENGTH_MIN
from ..ingestion.data_loader import ParsedData
from .statistical_tests import (
    adf_test, kpss_test, combined_stationarity,
    ljungbox_test, archlm_test, mannkendall_test,
    jarquebera_test, linearity_test, intermittency_test,
)
from .seasonal_detector import detect_seasonality, pacf_values, _acf_values
from .report import AnalysisReport

logger = logging.getLogger(__name__)


class Analyzer:
    """
    Stateless Part-1 engine: characterises a time series and returns
    an AnalysisReport with all statistical flags and raw test results.

    Usage
    -----
    from ts_recommender import Analyzer

    report = Analyzer().analyze(parsed_data)
    report.print_report()
    """

    def analyze(self, data: ParsedData) -> AnalysisReport:
        x      = data.target.to_numpy(dtype=float)
        n      = data.n_obs
        period = data.inferred_period
        freq   = data.frequency

        logger.info("=" * 60)
        logger.info("Analyzer.analyze() | n=%d | freq=%s | period=%d", n, freq, period)
        logger.info("=" * 60)

        # ── Data quality ──────────────────────────────────────────────────
        missing_pct   = float(data.target.isna().mean() * 100)
        q1, q3        = float(np.nanpercentile(x, 25)), float(np.nanpercentile(x, 75))
        iqr           = q3 - q1
        outlier_count = int(np.sum((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)))

        # ── 1. Stationarity ───────────────────────────────────────────────
        adf  = adf_test(x)
        kpss = kpss_test(x)
        stat = combined_stationarity(adf, kpss)

        # ── 2. Trend ──────────────────────────────────────────────────────
        mk = mannkendall_test(x)

        # ── 3. Seasonality ────────────────────────────────────────────────
        seas = detect_seasonality(x, period)

        # ── Extract STL residuals for downstream tests ────────────────────
        # Must remove deterministic structure (trend + seasonality) before
        # testing for ARCH/autocorrelation to avoid false positives.
        stl_resid  = seas["evidence"]["stl"]["residual"]
        valid_mask = ~np.isnan(stl_resid)
        x_resid    = stl_resid[valid_mask] if valid_mask.sum() > 20 else x

        # ── 4. Autocorrelation ────────────────────────────────────────────
        lb = ljungbox_test(x_resid)

        # ── 5. Volatility (ARCH) ──────────────────────────────────────────
        arch = archlm_test(x_resid)

        # ── 6. Normality ──────────────────────────────────────────────────
        jb = jarquebera_test(x_resid)

        # ── 7. Linearity ──────────────────────────────────────────────────
        lin = linearity_test(x_resid)

        # ── 8. Intermittency ─────────────────────────────────────────────
        imd = intermittency_test(x)

        # Intermittent demand always produces variance spikes; suppress the
        # false ARCH flag so the dedicated IMD model is not wrongly excluded.
        if imd["intermittent"]:
            arch = {**arch, "arch_effects": False,
                    "interpretation": "Suppressed (intermittent demand series)"}

        # ── 9. ACF / PACF for modeling hints ─────────────────────────────
        max_lag  = min(40, n // 3)
        acf_arr  = _acf_values(x, max_lag)
        pacf_arr = pacf_values(x, nlags=max_lag)
        conf     = 1.96 / np.sqrt(n)
        sig_acf  = [k for k in range(1, max_lag + 1) if abs(acf_arr[k]) > conf]
        sig_pacf = [k for k in range(1, max_lag + 1) if abs(pacf_arr[k]) > conf]

        config_hints: Dict[str, Any] = {
            "suggested_p":        sig_pacf[0] if sig_pacf else 0,
            "suggested_q":        sig_acf[0]  if sig_acf  else 0,
            "seasonal_period":    period,
            "sig_acf_lags":       sig_acf[:10],
            "sig_pacf_lags":      sig_pacf[:10],
            "needs_differencing": stat["status"] in ("non_stationary", "difference_stationary"),
        }

        raw_tests: Dict[str, Any] = {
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
        }

        report = AnalysisReport(
            # Data profile
            n_obs          = n,
            frequency      = freq,
            date_start     = data.date_start,
            date_end       = data.date_end,
            target_col     = data.target_col,
            exog_cols      = data.exog_cols,
            series_length  = data.series_length_label,
            missing_pct    = missing_pct,
            outlier_count  = outlier_count,
            # Statistical flags
            stationary              = stat["status"] == "stationary",
            stationarity_status     = stat["status"],
            trend                   = mk["trend"],
            trend_direction         = mk["direction"],
            trend_strength          = mk["strength"],
            seasonal                = seas["seasonal"],
            seasonality_period      = period,
            seasonality_strength    = seas["seasonal_strength"],
            multi_seasonal          = seas["multi_seasonal"],
            autocorrelated          = lb["autocorrelated"],
            arch_effects            = arch["arch_effects"],
            normal_residuals        = jb["normal"],
            is_linear               = lin["is_linear"],
            intermittent            = imd["intermittent"],
            intermittent_zero_ratio = imd["zero_ratio"],
            has_exog                = data.is_multivariate,
            is_multivariate         = data.is_multivariate,
            # Hints + raw
            config_hints = config_hints,
            raw_tests    = raw_tests,
        )

        self._log_summary(report)
        return report

    @staticmethod
    def _log_summary(r: AnalysisReport) -> None:
        logger.info("─" * 50)
        logger.info("ANALYSIS SUMMARY")
        logger.info("─" * 50)
        flags = [
            ("Stationary",     r.stationary,     f"({r.stationarity_status})"),
            ("Trend",          r.trend,           f"({r.trend_direction}, str={r.trend_strength:.2f})"),
            ("Seasonal",       r.seasonal,        f"(period={r.seasonality_period}, str={r.seasonality_strength:.2f})"),
            ("Multi-seasonal", r.multi_seasonal,  ""),
            ("Autocorrelated", r.autocorrelated,  ""),
            ("ARCH effects",   r.arch_effects,    ""),
            ("Linear",         r.is_linear,       ""),
            ("Intermittent",   r.intermittent,    f"(zero_ratio={r.intermittent_zero_ratio:.2f})"),
            ("Has Exogenous",  r.has_exog,        f"({r.exog_cols})"),
            ("Series length",  True,              f"{r.series_length} (n={r.n_obs})"),
        ]
        for label, val, note in flags:
            tick = "✓" if val else "✗"
            logger.info("  [%s] %-20s %s", tick, label, note)
        logger.info("─" * 50)
