import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class AnalysisReport:
    """
    Typed output of Part 1 (Statistical Analysis).

    Contains the full statistical characterisation of a time series:
    data profile, fingerprint flags, raw test results, and modeling hints.
    """

    # ── Data profile ─────────────────────────────────────────────────────────
    n_obs:          int
    frequency:      str
    date_start:     str
    date_end:       str
    target_col:     str
    exog_cols:      List[str]
    series_length:  str
    missing_pct:    float
    outlier_count:  int

    # ── Statistical flags ────────────────────────────────────────────────────
    stationary:              bool
    stationarity_status:     str   # stationary | trend_stationary | difference_stationary | non_stationary
    trend:                   bool
    trend_direction:         str
    trend_strength:          float
    seasonal:                bool
    seasonality_period:      int
    seasonality_strength:    float
    multi_seasonal:          bool
    autocorrelated:          bool
    arch_effects:            bool
    normal_residuals:        bool
    is_linear:               bool
    intermittent:            bool
    intermittent_zero_ratio: float
    has_exog:                bool
    is_multivariate:         bool

    # ── Modeling hints ───────────────────────────────────────────────────────
    config_hints: Dict[str, Any]

    # ── Raw test results (full auditability) ─────────────────────────────────
    raw_tests: Dict[str, Any]

    # ─────────────────────────────────────────────────────────────────────────
    def print_report(self) -> None:
        """Print a rich, industry-grade analysis report to the console."""
        _banner("TIME SERIES ANALYSIS REPORT")

        # ── Data Profile ──────────────────────────────────────────────────
        _section("DATA PROFILE")
        exog_str    = ", ".join(self.exog_cols) if self.exog_cols else "None"
        missing_str = f"{self.missing_pct:.1f}%" if self.missing_pct > 0 else "None"
        outlier_str = (f"{self.outlier_count} detected (IQR method)"
                       if self.outlier_count > 0 else "None")
        _row("Observations",   str(self.n_obs))
        _row("Date range",     f"{self.date_start} → {self.date_end}")
        _row("Frequency",      _freq_label(self.frequency))
        _row("Target",         self.target_col)
        _row("Exogenous",      exog_str)
        _row("Series length",  f"{self.series_length.title()} ({self.n_obs} obs)")
        _row("Missing values", missing_str)
        _row("Outliers",       outlier_str)

        # ── Statistical Fingerprint ───────────────────────────────────────
        _section("STATISTICAL FINGERPRINT")

        rt   = self.raw_tests
        adf  = rt.get("adf", {})
        kpss = rt.get("kpss", {})
        mk   = rt.get("mann_kendall", {})
        seas = rt.get("seasonality", {})
        lb   = rt.get("ljung_box", {})
        arch = rt.get("arch_lm", {})
        lin  = rt.get("linearity", {})
        imd  = rt.get("intermittency", {})

        ev   = seas.get("evidence", {})
        stl_str = f"STL={ev.get('stl', {}).get('seasonal_strength', 0):.2f}"
        fft_chk = "✓" if ev.get("fft", {}).get("dominant_period") else "✗"
        acf_chk = "✓" if ev.get("acf", {}).get("acf_confirms") else "✗"

        stat_label = self.stationarity_status.replace("_", " ").title()
        _fp_row("Stationarity",
                self.stationary,
                stat_label,
                f"ADF p={_pf(adf.get('p_value_approx'))} | KPSS p={_pf(kpss.get('p_value'))}")
        _fp_row("Trend",
                self.trend,
                f"{self.trend_direction.title()} (str={self.trend_strength:.2f})",
                f"Mann-Kendall z={mk.get('statistic', 0):.2f}, p={_pf(mk.get('p_value'))}")
        _fp_row("Seasonality",
                self.seasonal,
                f"Period={self.seasonality_period}, str={self.seasonality_strength:.2f}",
                f"{stl_str} | FFT {fft_chk} | ACF {acf_chk}")
        _fp_row("Multi-seasonal",  self.multi_seasonal,  "", "")
        _fp_row("Autocorrelated",  self.autocorrelated,  "",
                f"Ljung-Box Q={lb.get('statistic', 0):.1f}, p={_pf(lb.get('p_value'))}")
        _fp_row("ARCH effects",    self.arch_effects,    "",
                f"ARCH-LM p={_pf(arch.get('p_value'))}, sq_acf1={arch.get('sq_acf1', 0):.3f}")
        _fp_row("Non-linear",
                not self.is_linear,
                "Linear" if self.is_linear else "Non-linear",
                f"F-test p={_pf(lin.get('p_value'))}")
        _fp_row("Intermittent",
                self.intermittent,
                f"{self.intermittent_zero_ratio:.1%} zeros", "")

        # ── Modeling Hints ────────────────────────────────────────────────
        _section("MODELING HINTS")
        h = self.config_hints
        _row("AR order p",          f"{h.get('suggested_p', '?')}  (PACF cutoff)")
        _row("MA order q",          f"{h.get('suggested_q', '?')}  (ACF cutoff)")
        _row("Needs differencing",  "Yes" if h.get("needs_differencing") else "No")
        _row("Seasonal period s",   str(h.get("seasonal_period", "?")))
        if h.get("sig_acf_lags"):
            _row("Sig. ACF lags",   str(h["sig_acf_lags"]))
        if h.get("sig_pacf_lags"):
            _row("Sig. PACF lags",  str(h["sig_pacf_lags"]))

        # ── Test Details ──────────────────────────────────────────────────
        _section("TEST DETAILS")
        jb = rt.get("jarque_bera", {})
        _test_row("ADF",
                  f"t={adf.get('statistic', 0):.3f}, p={_pf(adf.get('p_value_approx'))}",
                  adf.get("interpretation", ""))
        _test_row("KPSS",
                  f"stat={kpss.get('statistic', 0):.3f}, p={_pf(kpss.get('p_value'))}",
                  kpss.get("interpretation", ""))
        _test_row("Mann-Kendall",
                  f"z={mk.get('statistic', 0):.3f}, p={_pf(mk.get('p_value'))}",
                  mk.get("interpretation", ""))
        _test_row("Ljung-Box",
                  f"Q={lb.get('statistic', 0):.2f}, p={_pf(lb.get('p_value'))}, lags={lb.get('lags', '?')}",
                  lb.get("interpretation", ""))
        _test_row("ARCH-LM",
                  f"LM={arch.get('statistic', 0):.2f}, p={_pf(arch.get('p_value'))}",
                  arch.get("interpretation", ""))
        _test_row("Jarque-Bera",
                  f"stat={jb.get('statistic', 0):.2f}, p={_pf(jb.get('p_value'))}",
                  jb.get("interpretation", ""))
        _test_row("Linearity F",
                  f"F={lin.get('statistic', 0):.2f}, p={_pf(lin.get('p_value'))}",
                  lin.get("interpretation", ""))
        _test_row("Intermittency",
                  f"{imd.get('zero_ratio', 0):.1%} zeros",
                  imd.get("interpretation", ""))

        _banner("END OF ANALYSIS REPORT")

    # ─────────────────────────────────────────────────────────────────────────
    def to_dict(self) -> Dict[str, Any]:
        """Return scorer-compatible fingerprint dict."""
        return {
            "stationary":                self.stationary,
            "stationarity_status":       self.stationarity_status,
            "trend":                     self.trend,
            "trend_direction":           self.trend_direction,
            "trend_strength":            self.trend_strength,
            "seasonal":                  self.seasonal,
            "seasonality_period":        self.seasonality_period,
            "seasonality_strength":      self.seasonality_strength,
            "trend_component_strength":  self.raw_tests.get("seasonality", {}).get("trend_strength", 0.0),
            "multi_seasonal":            self.multi_seasonal,
            "autocorrelated":            self.autocorrelated,
            "arch_effects":              self.arch_effects,
            "normal_residuals":          self.normal_residuals,
            "is_linear":                 self.is_linear,
            "intermittent":              self.intermittent,
            "intermittent_zero_ratio":   self.intermittent_zero_ratio,
            "has_exog":                  self.has_exog,
            "is_multivariate":           self.is_multivariate,
            "exog_cols":                 self.exog_cols,
            "series_length":             self.series_length,
            "n_obs":                     self.n_obs,
            "frequency":                 self.frequency,
            "config_hints":              self.config_hints,
            "raw_tests":                 self.raw_tests,
        }

    def to_json(self, path: str) -> None:
        """Save analysis report as JSON."""
        payload = self.to_dict()
        payload.pop("raw_tests", None)  # strip arrays for clean JSON
        Path(path).write_text(json.dumps(payload, indent=2, default=_json_safe))
        logger.info("Analysis report saved → %s", path)

    def __repr__(self) -> str:
        flags = []
        if self.trend:        flags.append(f"trend({self.trend_direction})")
        if self.seasonal:     flags.append(f"seasonal(p={self.seasonality_period})")
        if self.autocorrelated: flags.append("autocorr")
        if self.arch_effects: flags.append("ARCH")
        if self.intermittent: flags.append("intermittent")
        return (f"AnalysisReport(n={self.n_obs}, freq={self.frequency}, "
                f"[{', '.join(flags) or 'no flags'}])")


# ─────────────────────────────────────────────────────────────────────────────
#  Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────
def _banner(text: str) -> None:
    width = 70
    print("\n" + "╔" + "═" * (width - 2) + "╗")
    pad = (width - 2 - len(text)) // 2
    print("║" + " " * pad + text + " " * (width - 2 - pad - len(text)) + "║")
    print("╚" + "═" * (width - 2) + "╝")


def _section(title: str) -> None:
    print(f"\n  ── {title} {'─' * max(0, 56 - len(title))}")


def _row(label: str, value: str) -> None:
    print(f"  {label:<22}: {value}")


def _fp_row(label: str, flag: bool, detail: str, evidence: str) -> None:
    tick = "✓" if flag else "✗"
    detail_str   = f"  {detail}"   if detail   else ""
    evidence_str = f"  [{evidence}]" if evidence else ""
    print(f"  {tick} {label:<18}{detail_str:<30}{evidence_str}")


def _test_row(name: str, stats_str: str, interp: str) -> None:
    print(f"  {name:<15}: {stats_str:<42}→ {interp}")


def _freq_label(freq: str) -> str:
    return {
        "H": "Hourly (H)",
        "D": "Daily (D)",
        "W": "Weekly (W)",
        "M": "Monthly (M)",
        "Q": "Quarterly (Q)",
        "Y": "Annual (Y)",
        "B": "Business Daily (B)",
    }.get(freq, freq)


def _pf(p) -> str:
    if p is None:
        return "N/A"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def _json_safe(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if obj in (float("-inf"), float("inf")):
        return None
    return str(obj)
