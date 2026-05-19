"""
engine/recommender.py
=====================
Main orchestrator — Layer 3.

Connects DataLoader → FingerprintExtractor → Scorer
and returns a RecommendationResult object.

Usage
-----
from recommender import Recommender

rec = Recommender()
result = rec.recommend("data.csv", target_col="sales")
result.print_report()
"""

import logging
from typing import Union, Optional, List, Dict, Any
from pathlib import Path
import pandas as pd

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data_loader import DataLoader, ParsedData
from fingerprint import FingerprintExtractor
from scorer import score_all_models

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
class RecommendationResult:
    """
    Container for the full recommendation output.

    Attributes
    ----------
    ranked_models   : all models sorted by score (disqualified at end)
    fingerprint     : the statistical fingerprint of the data
    parsed_data     : the parsed input data object
    top_n           : the top eligible models
    """

    def __init__(
        self,
        ranked_models: List[Dict[str, Any]],
        fingerprint:   Dict[str, Any],
        parsed_data:   ParsedData,
        top_n:         int = 2,
    ):
        self.ranked_models = ranked_models
        self.fingerprint   = fingerprint
        self.parsed_data   = parsed_data
        self.top_n         = top_n

    @property
    def top_models(self) -> List[Dict[str, Any]]:
        return [r for r in self.ranked_models if not r["disqualified"]][:self.top_n]

    @property
    def best(self) -> Optional[Dict[str, Any]]:
        eligible = [r for r in self.ranked_models if not r["disqualified"]]
        return eligible[0] if eligible else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fingerprint":   self.fingerprint,
            "top_models":    self.top_models,
            "all_models":    self.ranked_models,
        }

    # ── Pretty console report ─────────────────────────────────────────────
    def print_report(self, top_n: int = None):
        top_n = top_n or self.top_n
        fp    = self.fingerprint
        pd_   = self.parsed_data

        _banner("TIME SERIES MODEL RECOMMENDER — REPORT")

        # ── Data Profile ──────────────────────────────────────────────────
        _section("DATA PROFILE")
        print(f"  Observations : {fp['n_obs']}")
        print(f"  Frequency    : {fp['frequency']}")
        print(f"  Series length: {fp['series_length']}")
        print(f"  Target       : {pd_.target_col}")
        print(f"  Exogenous    : {pd_.exog_cols if pd_.exog_cols else 'None'}")

        # ── Fingerprint ───────────────────────────────────────────────────
        _section("STATISTICAL FINGERPRINT")
        flags = [
            ("Stationarity",     fp['stationarity_status'].replace('_', ' ').title()),
            ("Trend",            f"{'Yes' if fp['trend'] else 'No'} ({fp['trend_direction']}, strength={fp['trend_strength']:.2f})"),
            ("Seasonal",         f"{'Yes' if fp['seasonal'] else 'No'} (period={fp['seasonality_period']}, strength={fp['seasonality_strength']:.2f})"),
            ("Multi-seasonal",   "Yes" if fp['multi_seasonal'] else "No"),
            ("Autocorrelated",   "Yes" if fp['autocorrelated'] else "No"),
            ("ARCH/Volatility",  "Yes" if fp['arch_effects'] else "No"),
            ("Non-linear",       "Yes" if not fp['is_linear'] else "No"),
            ("Intermittent",     f"Yes ({fp['intermittent_zero_ratio']:.1%} zeros)" if fp['intermittent'] else "No"),
            ("Exogenous vars",   "Yes" if fp['has_exog'] else "No"),
        ]
        for label, val in flags:
            print(f"  {label:<22}: {val}")

        # ── Top Recommendations ───────────────────────────────────────────
        _section(f"TOP {top_n} RECOMMENDED MODELS")
        eligible = [r for r in self.ranked_models if not r["disqualified"]]
        if not eligible:
            print("  ⚠ No models qualified. Check your data characteristics.")
        else:
            for i, r in enumerate(eligible[:top_n], 1):
                _model_block(r, i)

        # ── Config Hints for #1 ───────────────────────────────────────────
        if self.best and self.best.get("config_hint"):
            _section(f"CONFIGURATION HINTS — {self.best['model']}")
            for k, v in self.best["config_hint"].items():
                print(f"  {k:<28}: {v}")
            hints = fp.get("config_hints", {})
            print(f"  {'Suggested AR order (p)':<28}: {hints.get('suggested_p', '?')}")
            print(f"  {'Suggested MA order (q)':<28}: {hints.get('suggested_q', '?')}")
            print(f"  {'Needs differencing':<28}: {hints.get('needs_differencing', False)}")
            print(f"  {'Seasonal period (s)':<28}: {hints.get('seasonal_period', '?')}")

        # ── Disqualified Models ───────────────────────────────────────────
        disq = [r for r in self.ranked_models if r["disqualified"]]
        if disq:
            _section("DISQUALIFIED MODELS (WHY NOT)")
            for r in disq:
                reason = r["warnings"][0] if r["warnings"] else (r["reasons"][0] if r["reasons"] else "—")
                print(f"  ✗ {r['model']:<20} {reason}")

        _banner("END OF REPORT")

    def __repr__(self) -> str:
        best = self.best
        return (
            f"RecommendationResult("
            f"best='{best['model'] if best else None}', "
            f"eligible={len([r for r in self.ranked_models if not r['disqualified']])}/"
            f"{len(self.ranked_models)})"
        )


# ─────────────────────────────────────────────────────────────────────────────
class Recommender:
    """
    End-to-end time series model recommender.

    Parameters
    ----------
    top_n : number of top models to highlight in report (default 3)
    """

    def __init__(self, top_n: int = 2):
        self.top_n    = top_n
        self.loader   = DataLoader()
        self.extractor = FingerprintExtractor()

    def recommend(
        self,
        source:       Union[str, Path, pd.DataFrame],
        target_col:   Optional[str]       = None,
        datetime_col: Optional[str]       = None,
        exog_cols:    Optional[List[str]] = None,
        frequency:    Optional[str]       = None,
    ) -> RecommendationResult:
        """
        Full pipeline: load → fingerprint → score → rank.

        Parameters
        ----------
        source       : CSV path, Excel path, or DataFrame
        target_col   : column to forecast (auto-detected if None)
        datetime_col : date column name (auto-detected if None)
        exog_cols    : list of exogenous columns (auto-detected if None)
        frequency    : override frequency inference ('D','W','M','Q','Y','H')

        Returns
        -------
        RecommendationResult
        """
        logger.info("━" * 60)
        logger.info("Recommender.recommend() START")
        logger.info("━" * 60)

        # Layer 1: Load data
        parsed = self.loader.load(
            source       = source,
            target_col   = target_col,
            datetime_col = datetime_col,
            exog_cols    = exog_cols,
            frequency    = frequency,
        )

        # Layer 2: Extract fingerprint
        fp = self.extractor.extract(parsed)

        # Layer 3: Score all models
        ranked = score_all_models(fp)

        logger.info("Scoring complete. Eligible: %d / %d",
                    sum(1 for r in ranked if not r["disqualified"]), len(ranked))

        result = RecommendationResult(
            ranked_models = ranked,
            fingerprint   = fp,
            parsed_data   = parsed,
            top_n         = self.top_n,
        )

        logger.info("Best model: %s (score=%.1f, confidence=%s)",
                    result.best["model"] if result.best else "None",
                    result.best["score"] if result.best else 0,
                    result.best["confidence"] if result.best else "N/A")

        return result


# ─────────────────────────────────────────────────────────────────────────────
#  Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────
def _banner(text: str):
    width = 62
    print("\n" + "═" * width)
    print(f"  {text}")
    print("═" * width)

def _section(title: str):
    print(f"\n  ── {title} {'─' * max(0, 54 - len(title))}")

def _model_block(r: Dict[str, Any], rank: int):
    medal = {1: "🥇", 2: "🥈"}.get(rank, f"#{rank}")
    print(f"\n  {medal}  [{rank}] {r['model']}  |  Score: {r['score']:.0f}  |  Confidence: {r['confidence']}")
    print(f"       {r['description'][:80]}")
    for reason in r["reasons"][:6]:
        print(f"         {reason}")
    for warn in r["warnings"]:
        print(f"         {warn}")
