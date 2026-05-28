import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, Optional, List

from ..config import FREQ_TO_PERIOD, LENGTH_SHORT_MAX, LENGTH_MEDIUM_MAX, LENGTH_LONG_MAX

logger = logging.getLogger(__name__)


class ParsedData:
    """Container holding the parsed series and all inferred metadata."""

    def __init__(
        self,
        series: pd.DataFrame,
        target_col: str,
        datetime_col: str,
        frequency: str,
        inferred_period: int,
        n_obs: int,
        is_multivariate: bool,
        exog_cols: List[str],
        series_length_label: str,
    ):
        self.series              = series
        self.target_col          = target_col
        self.datetime_col        = datetime_col
        self.frequency           = frequency
        self.inferred_period     = inferred_period
        self.n_obs               = n_obs
        self.is_multivariate     = is_multivariate
        self.exog_cols           = exog_cols
        self.series_length_label = series_length_label

    @property
    def target(self) -> pd.Series:
        return self.series[self.target_col]

    @property
    def exog(self) -> Optional[pd.DataFrame]:
        if self.exog_cols:
            return self.series[self.exog_cols]
        return None

    @property
    def date_start(self) -> str:
        return str(self.series.index[0].date())

    @property
    def date_end(self) -> str:
        return str(self.series.index[-1].date())

    def __repr__(self) -> str:
        return (
            f"ParsedData("
            f"n_obs={self.n_obs}, "
            f"freq='{self.frequency}', "
            f"period={self.inferred_period}, "
            f"target='{self.target_col}', "
            f"exog={self.exog_cols}, "
            f"length='{self.series_length_label}')"
        )


class DataLoader:
    """
    Generic time series data loader.

    Usage
    -----
    loader = DataLoader()
    parsed = loader.load("data.csv", target_col="sales")
    """

    def load(
        self,
        source: Union[str, Path, pd.DataFrame],
        target_col: Optional[str] = None,
        datetime_col: Optional[str] = None,
        exog_cols: Optional[List[str]] = None,
        frequency: Optional[str] = None,
    ) -> ParsedData:
        """
        Parameters
        ----------
        source       : file path (str/Path) or existing DataFrame
        target_col   : column to forecast (auto-detected if None)
        datetime_col : datetime column name (auto-detected if None)
        exog_cols    : exogenous columns; auto-detected if None
        frequency    : pandas offset alias (D/W/M/Q/Y/H); inferred if None
        """
        df = self._read_source(source)
        df = self._ensure_columns_clean(df)

        datetime_col = datetime_col or self._detect_datetime_col(df)
        df = self._set_datetime_index(df, datetime_col)
        df = df.sort_index()

        target_col = target_col or self._detect_target_col(df, datetime_col)
        self._validate_target(df, target_col)

        exog_cols = self._resolve_exog(df, target_col, exog_cols)
        frequency  = frequency or self._infer_frequency(df)
        period     = self._resolve_period(frequency, df.index)

        n_obs        = len(df)
        is_multiv    = len(exog_cols) > 0
        length_label = self._length_label(n_obs)

        logger.info(
            "Loaded | n_obs=%d | freq=%s | period=%d | target='%s' | exog=%s | length=%s",
            n_obs, frequency, period, target_col, exog_cols, length_label,
        )

        return ParsedData(
            series              = df[[target_col] + exog_cols],
            target_col          = target_col,
            datetime_col        = datetime_col,
            frequency           = frequency,
            inferred_period     = period,
            n_obs               = n_obs,
            is_multivariate     = is_multiv,
            exog_cols           = exog_cols,
            series_length_label = length_label,
        )

    def _read_source(self, source) -> pd.DataFrame:
        if isinstance(source, pd.DataFrame):
            logger.debug("Source is DataFrame — using directly.")
            return source.copy()
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        ext = path.suffix.lower()
        if ext == ".csv":
            df = pd.read_csv(path)
        elif ext in (".xls", ".xlsx"):
            df = pd.read_excel(path)
        else:
            raise ValueError(f"Unsupported file type: {ext}. Use CSV or Excel.")
        logger.debug("Read %d rows from '%s'", len(df), path)
        return df

    def _ensure_columns_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df.columns = [str(c).strip() for c in df.columns]
        return df

    def _detect_datetime_col(self, df: pd.DataFrame) -> str:
        if isinstance(df.index, pd.DatetimeIndex):
            df.reset_index(inplace=True)

        date_keywords = ["date", "time", "datetime", "timestamp", "period", "year", "month"]
        candidates = [c for c in df.columns if any(k in c.lower() for k in date_keywords)]
        check_order = candidates + [c for c in df.columns if c not in candidates]

        for col in check_order:
            try:
                parsed = pd.to_datetime(df[col])
                if parsed.notna().all():
                    logger.debug("Auto-detected datetime column: '%s'", col)
                    return col
            except Exception:
                continue
        raise ValueError(
            "Could not auto-detect a datetime column. "
            "Please pass `datetime_col='your_date_column'`."
        )

    def _set_datetime_index(self, df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        df = df.set_index(datetime_col)
        return df

    def _detect_target_col(self, df: pd.DataFrame, datetime_col: str) -> str:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            raise ValueError("No numeric columns found to use as target.")
        logger.debug("Auto-detected target column: '%s'", numeric_cols[0])
        return numeric_cols[0]

    def _validate_target(self, df: pd.DataFrame, target_col: str):
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in data.")
        if not pd.api.types.is_numeric_dtype(df[target_col]):
            raise ValueError(f"Target column '{target_col}' must be numeric.")

    def _resolve_exog(
        self,
        df: pd.DataFrame,
        target_col: str,
        exog_cols: Optional[List[str]],
    ) -> List[str]:
        if exog_cols is not None:
            return exog_cols
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        auto_exog = [c for c in numeric_cols if c != target_col]
        if auto_exog:
            logger.debug("Auto-detected exogenous columns: %s", auto_exog)
        return auto_exog

    def _infer_frequency(self, df: pd.DataFrame) -> str:
        try:
            inferred = pd.infer_freq(df.index)
            if inferred:
                freq = inferred[0].upper()
                if freq in FREQ_TO_PERIOD:
                    logger.debug("Inferred frequency: '%s' (raw='%s')", freq, inferred)
                    return freq
        except Exception:
            pass

        deltas = df.index.to_series().diff().dropna()
        median_days = deltas.median().days

        if median_days <= 1:
            freq = "H" if median_days == 0 else "D"
        elif median_days <= 10:
            freq = "D"
        elif median_days <= 14:
            freq = "W"
        elif median_days <= 45:
            freq = "M"
        elif median_days <= 100:
            freq = "Q"
        else:
            freq = "Y"

        logger.debug("Frequency inferred via median delta (%d days): '%s'", median_days, freq)
        return freq

    def _resolve_period(self, frequency: str, index: pd.DatetimeIndex) -> int:
        base_freq = frequency[0].upper()
        if base_freq in FREQ_TO_PERIOD:
            return FREQ_TO_PERIOD[base_freq]
        return 1

    @staticmethod
    def _length_label(n: int) -> str:
        if n <= LENGTH_SHORT_MAX:
            return "short"
        elif n <= LENGTH_MEDIUM_MAX:
            return "medium"
        elif n <= LENGTH_LONG_MAX:
            return "long"
        return "very_long"
