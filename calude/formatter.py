"""
output/formatter.py
====================
Produces structured JSON-serialisable output from a RecommendationResult.
Useful for API integration, logging systems, and downstream pipelines.
"""

import json
import logging
from typing import Dict, Any, List
from pathlib import Path

logger = logging.getLogger(__name__)


def result_to_json(result, indent: int = 2) -> str:
    """Serialise a RecommendationResult to a JSON string."""
    fp = result.fingerprint

    payload = {
        "data_profile": {
            "n_obs":          fp["n_obs"],
            "frequency":      fp["frequency"],
            "series_length":  fp["series_length"],
            "target_col":     result.parsed_data.target_col,
            "exog_cols":      result.parsed_data.exog_cols,
        },
        "fingerprint": {
            k: v for k, v in fp.items()
            if k not in ("raw_tests", "config_hints")
            and not isinstance(v, list) or k == "exog_cols"
        },
        "config_hints": fp.get("config_hints", {}),
        "recommendations": {
            "top_models": [
                _format_model(r) for r in result.top_models
            ],
            "all_eligible": [
                _format_model(r)
                for r in result.ranked_models
                if not r["disqualified"]
            ],
            "disqualified": [
                {
                    "model":  r["model"],
                    "reason": r["warnings"][0] if r["warnings"] else
                              (r["reasons"][0] if r["reasons"] else "—"),
                }
                for r in result.ranked_models
                if r["disqualified"]
            ],
        },
        "statistical_tests": {
            test_name: {
                k: v for k, v in test_result.items()
                if k != "interpretation"
            }
            for test_name, test_result in fp.get("raw_tests", {}).items()
            if isinstance(test_result, dict) and "test" in test_result
        },
    }

    return json.dumps(payload, indent=indent, default=_json_safe)


def save_json(result, path: str):
    """Save recommendation result as JSON to disk."""
    content = result_to_json(result)
    Path(path).write_text(content)
    logger.info("JSON report saved to: %s", path)
    return path


def _format_model(r: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "rank":        r["rank"],
        "model":       r["model"],
        "score":       round(r["score"], 1),
        "confidence":  r["confidence"],
        "description": r["description"],
        "reasons":     r["reasons"],
        "warnings":    r["warnings"],
        "config_hint": r["config_hint"],
    }


def _json_safe(obj):
    """JSON serialiser fallback for numpy types etc."""
    try:
        import numpy as np
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if obj == float('-inf') or obj == float('inf'):
            return None
    except ImportError:
        pass
    return str(obj)
