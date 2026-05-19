from typing import Union, Optional, List, Dict, Any
import pandas as pd
from pathlib import Path

from data_loader import DataLoader
from fingerprint import FingerprintExtractor


class TimeSeriesDiagnostics:
    """
    Standalone statistical diagnostics engine.
    No model scoring. No recommendation logic.
    """

    def __init__(self):
        self.loader = DataLoader()
        self.extractor = FingerprintExtractor()

    def analyze(
        self,
        source: Union[str, Path, pd.DataFrame],
        target_col: str,
        datetime_col: Optional[str] = None,
        exog_cols: Optional[List[str]] = None,
        frequency: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Returns full fingerprint object.
        """
        parsed = self.loader.load(
            source=source,
            target_col=target_col,
            datetime_col=datetime_col,
            exog_cols=exog_cols,
            frequency=frequency,
        )

        fp = self.extractor.extract(parsed)
        return fp

    def summary(self, fp: Dict[str, Any]) -> Dict[str, Any]:
        """
        Returns cleaned test summary (no arrays).
        """
        summary = {}

        for name, test in fp["raw_tests"].items():
            clean = {}
            for k, v in test.items():
                if not hasattr(v, "shape") and not isinstance(v, dict):
                    clean[k] = v
            summary[name] = clean

        return summary