"""
Standalone statistical diagnostics — Part 1 only, no model scoring.
Run from within ts_recommender/:  python diagnostics.py
"""
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from ts_recommender.ingestion.data_loader import DataLoader
from ts_recommender.analysis.fingerprint import Analyzer
from ts_recommender.analysis.report import AnalysisReport


class TimeSeriesDiagnostics:
    """
    Standalone statistical diagnostics engine.
    Returns an AnalysisReport with no model scoring.
    """

    def __init__(self):
        self.loader   = DataLoader()
        self.analyzer = Analyzer()

    def analyze(
        self,
        source:       Union[str, Path, pd.DataFrame],
        target_col:   Optional[str]       = None,
        datetime_col: Optional[str]       = None,
        exog_cols:    Optional[List[str]] = None,
        frequency:    Optional[str]       = None,
    ) -> AnalysisReport:
        parsed = self.loader.load(
            source       = source,
            target_col   = target_col,
            datetime_col = datetime_col,
            exog_cols    = exog_cols,
            frequency    = frequency,
        )
        return self.analyzer.analyze(parsed)
