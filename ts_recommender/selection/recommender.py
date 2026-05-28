"""
Part 2 orchestrator: takes a ParsedData (or raw source), runs Part 1 analysis,
then scores all models and returns a RecommendationResult.

Pipeline
--------
  DataLoader → ParsedData → Analyzer → AnalysisReport → Scorer → RecommendationResult
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from ..ingestion.data_loader import DataLoader, ParsedData
from ..analysis.fingerprint import Analyzer
from ..analysis.report import AnalysisReport, _banner, _section
from .scorer import score_all_models

logger = logging.getLogger(__name__)


class RecommendationResult:
    """
    Full pipeline output: analysis report + ranked model list.

    Attributes
    ----------
    analysis_report : AnalysisReport  (Part 1 output)
    ranked_models   : all models sorted by score (disqualified last)
    parsed_data     : the parsed input data object
    top_n           : number of top models to highlight
    """

    def __init__(
        self,
        ranked_models:   List[Dict[str, Any]],
        analysis_report: AnalysisReport,
        parsed_data:     ParsedData,
        top_n:           int = 3,
    ):
        self.ranked_models   = ranked_models
        self.analysis_report = analysis_report
        self.parsed_data     = parsed_data
        self.top_n           = top_n

    # ── backward-compat property ──────────────────────────────────────────
    @property
    def fingerprint(self) -> Dict[str, Any]:
        return self.analysis_report.to_dict()

    @property
    def top_models(self) -> List[Dict[str, Any]]:
        return [r for r in self.ranked_models if not r["disqualified"]][:self.top_n]

    @property
    def best(self) -> Optional[Dict[str, Any]]:
        eligible = [r for r in self.ranked_models if not r["disqualified"]]
        return eligible[0] if eligible else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "analysis":    self.analysis_report.to_dict(),
            "top_models":  self.top_models,
            "all_models":  self.ranked_models,
        }

    # ─────────────────────────────────────────────────────────────────────
    def print_report(self, top_n: int = None) -> None:
        """Print the full report: analysis first, then model recommendations."""
        top_n = top_n or self.top_n

        # Part 1 output
        self.analysis_report.print_report()

        # Part 2 output
        _banner("MODEL SELECTION REPORT")

        _section(f"TOP {top_n} RECOMMENDED MODELS")
        eligible = [r for r in self.ranked_models if not r["disqualified"]]
        if not eligible:
            print("  ⚠  No models qualified. Check your data characteristics.")
        else:
            for i, r in enumerate(eligible[:top_n], 1):
                _model_block(r, i)

        if self.best and self.best.get("config_hint"):
            _section(f"CONFIGURATION HINTS — {self.best['model']}")
            for k, v in self.best["config_hint"].items():
                print(f"  {k:<30}: {v}")
            h = self.analysis_report.config_hints
            print(f"  {'Suggested AR order (p)':<30}: {h.get('suggested_p', '?')}")
            print(f"  {'Suggested MA order (q)':<30}: {h.get('suggested_q', '?')}")
            print(f"  {'Needs differencing':<30}: {h.get('needs_differencing', False)}")
            print(f"  {'Seasonal period (s)':<30}: {h.get('seasonal_period', '?')}")

        disq = [r for r in self.ranked_models if r["disqualified"]]
        if disq:
            _section("DISQUALIFIED MODELS")
            for r in disq:
                reason = (r["warnings"][0] if r["warnings"]
                          else (r["reasons"][0] if r["reasons"] else "—"))
                print(f"  ✗ {r['model']:<20} {reason}")

        _banner("END OF REPORT")

    def __repr__(self) -> str:
        best = self.best
        n_elig = len([r for r in self.ranked_models if not r["disqualified"]])
        return (f"RecommendationResult("
                f"best='{best['model'] if best else None}', "
                f"eligible={n_elig}/{len(self.ranked_models)})")


# ─────────────────────────────────────────────────────────────────────────────
class Recommender:
    """
    Full pipeline: data → analysis → model recommendation.

    Usage
    -----
    from ts_recommender import Recommender

    rec = Recommender()
    result = rec.recommend("data.csv", target_col="sales")
    result.print_report()
    """

    def __init__(self, top_n: int = 3):
        self.top_n    = top_n
        self.loader   = DataLoader()
        self.analyzer = Analyzer()

    def recommend(
        self,
        source:       Union[str, Path, pd.DataFrame],
        target_col:   Optional[str]       = None,
        datetime_col: Optional[str]       = None,
        exog_cols:    Optional[List[str]] = None,
        frequency:    Optional[str]       = None,
    ) -> RecommendationResult:
        """
        Full pipeline: load → analyse → score → rank.

        Parameters
        ----------
        source       : CSV path, Excel path, or DataFrame
        target_col   : column to forecast (auto-detected if None)
        datetime_col : date column name (auto-detected if None)
        exog_cols    : list of exogenous columns (auto-detected if None)
        frequency    : override frequency inference ('D','W','M','Q','Y','H')
        """
        logger.info("Recommender.recommend() START")

        parsed = self.loader.load(
            source       = source,
            target_col   = target_col,
            datetime_col = datetime_col,
            exog_cols    = exog_cols,
            frequency    = frequency,
        )

        report = self.analyzer.analyze(parsed)
        ranked = score_all_models(report.to_dict())

        n_elig = sum(1 for r in ranked if not r["disqualified"])
        logger.info("Scoring complete. Eligible: %d / %d", n_elig, len(ranked))

        result = RecommendationResult(
            ranked_models   = ranked,
            analysis_report = report,
            parsed_data     = parsed,
            top_n           = self.top_n,
        )

        if result.best:
            logger.info("Best model: %s (score=%.1f, confidence=%s)",
                        result.best["model"], result.best["score"],
                        result.best["confidence"])
        return result


# ─────────────────────────────────────────────────────────────────────────────
def _model_block(r: Dict[str, Any], rank: int) -> None:
    medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"#{rank}")
    print(f"\n  {medal}  [{rank}] {r['model']}  |  Score: {r['score']:.0f}  |  Confidence: {r['confidence']}")
    print(f"       {r['description'][:80]}")
    for reason in r["reasons"][:6]:
        print(f"         {reason}")
    for warn in r["warnings"]:
        print(f"         {warn}")
