"""
Quick benchmark runner — runs recommender on all 11 benchmark products.
Run from within ts_recommender/:  python runner.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from ts_recommender.selection.recommender import Recommender
from ts_recommender.tests.generate_benchmark import build_dataset

df = build_dataset()

FREQ_MAP = {
    "P1_SARIMA":    "W",
    "P2_ARIMA":     "W",
    "P3_ETS":       "W",
    "P4_GARCH":     "B",
    "P5_Prophet":   "D",
    "P6_IMD":       "W",
    "P7_XGBoost":   "W",
    "P8_AutoARIMA": "W",
    "P9_LinearReg": "W",
    "P10_SARIMAX":  "W",
    "P11_ARIMAX":   "W",
}

EXOG_MAP = {
    "P10_SARIMAX": ["promo", "price"],
    "P11_ARIMAX":  ["temperature"],
}

rec = Recommender()
for product in df["product"].unique():
    print(f"\n>>> {product}")
    subset = df[df["product"] == product].copy()
    result = rec.recommend(
        subset,
        target_col = "y",
        datetime_col = "ds",
        exog_cols  = EXOG_MAP.get(product, []),
        frequency  = FREQ_MAP.get(product, "W"),
    )
    result.print_report()
