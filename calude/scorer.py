"""
engine/scorer.py
=================
Translates a fingerprint dict into numerical scores for every model
using the model registry rules.

Scoring contract
----------------
  +30 per required condition met
  - ∞  if any required condition NOT met (disqualified)
  - ∞  if any disqualify condition IS met
  - ∞  if n_obs < min_obs
  +10 per preferred condition met
  - 5  per preferred condition not met
  - 3  per disliked condition met (soft penalty)
  tiebreaker: lower complexity wins
"""

import logging
from typing import Dict, Any, List, Tuple

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    SCORE_REQUIRES_MET, SCORE_PREFERS_MET, SCORE_PREFERS_MISS,
    SCORE_DISQUALIFIED, CONFIDENCE_HIGH_MIN, CONFIDENCE_MEDIUM_MIN,
)
from model_registry import MODEL_REGISTRY, _PERIOD

logger = logging.getLogger(__name__)

INF = float('inf')


# ─────────────────────────────────────────────────────────────────────────────
def _eval_condition(condition: str, fp: Dict[str, Any]) -> bool:
    """
    Evaluate a condition string against the fingerprint.

    Supported patterns:
      "key"               → fp[key] is True
      "not_key"           → fp[key] is False
      "series_length==X"  → fp["series_length"] == X
      "not_series_length==X" → fp["series_length"] != X  (not used but handled)
    """
    # series_length equality check
    if "series_length==" in condition:
        negated = condition.startswith("not_")
        cond    = condition.lstrip("not_")
        _, val  = cond.split("==")
        result  = fp["series_length"] == val.strip()
        return (not result) if negated else result

    # negation
    if condition.startswith("not_"):
        key = condition[4:]
        return not bool(fp.get(key, False))

    # plain boolean flag
    return bool(fp.get(condition, False))


# ─────────────────────────────────────────────────────────────────────────────
def score_model(
    model_name: str,
    profile: Dict[str, Any],
    fp: Dict[str, Any],
) -> Tuple[float, List[str], List[str], bool]:
    """
    Score a single model.

    Returns
    -------
    (score, reasons, warnings, disqualified)
    """
    reasons   : List[str] = []
    warnings  : List[str] = []
    score     : float     = 0.0
    period    : int       = fp.get("seasonality_period", 12)

    # ── Resolve min_obs (SARIMA / ETS / SARIMAX use 2*period) ─────────────
    raw_min_obs = profile.get("min_obs", 1)
    min_obs = (2 * period) if raw_min_obs == _PERIOD else raw_min_obs

    # ── Check n_obs ────────────────────────────────────────────────────────
    if fp["n_obs"] < min_obs:
        logger.debug("%s disqualified: n_obs=%d < min_obs=%d", model_name, fp["n_obs"], min_obs)
        return (
            SCORE_DISQUALIFIED,
            [],
            [f"Insufficient data: need ≥ {min_obs} obs (have {fp['n_obs']})"],
            True,
        )

    # ── Check disqualify conditions ────────────────────────────────────────
    for cond in profile.get("disqualify", []):
        if _eval_condition(cond, fp):
            reason = f"Disqualified: condition '{cond}' is True"
            logger.debug("%s disqualified by: %s", model_name, cond)
            return SCORE_DISQUALIFIED, [], [reason], True

    # ── Check required conditions ──────────────────────────────────────────
    for cond in profile.get("requires", []):
        if _eval_condition(cond, fp):
            score += SCORE_REQUIRES_MET
            reasons.append(f"✓ Required: {_human(cond)} — met")
        else:
            reason = f"✗ Required: {_human(cond)} — NOT met (disqualified)"
            logger.debug("%s disqualified: required '%s' not met", model_name, cond)
            return SCORE_DISQUALIFIED, [], [reason], True

    # ── Evaluate preferred conditions ──────────────────────────────────────
    for cond in profile.get("prefers", []):
        if _eval_condition(cond, fp):
            score += SCORE_PREFERS_MET
            reasons.append(f"✓ Prefers: {_human(cond)} — met (+{SCORE_PREFERS_MET})")
        else:
            score += SCORE_PREFERS_MISS
            reasons.append(f"○ Prefers: {_human(cond)} — not met ({SCORE_PREFERS_MISS})")

    # ── Soft penalties for disliked conditions ─────────────────────────────
    for cond in profile.get("dislikes", []):
        if _eval_condition(cond, fp):
            score -= 5
            warnings.append(f"⚠ Dislikes: {_human(cond)} is present (−3)")

    logger.debug("%s: score=%.1f, reasons=%d", model_name, score, len(reasons))
    return score, reasons, warnings, False


# ─────────────────────────────────────────────────────────────────────────────
def score_all_models(fp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Score every model in the registry against the fingerprint.

    Returns
    -------
    Sorted list of result dicts (best first).
    Disqualified models are appended at the end with score=-∞.
    """
    results = []

    for model_name, profile in MODEL_REGISTRY.items():
        score, reasons, warnings, disqualified = score_model(model_name, profile, fp)
        complexity = profile.get("complexity", 9)

        results.append({
            "model":        model_name,
            "score":        score,
            "disqualified": disqualified,
            "reasons":      reasons,
            "warnings":     warnings,
            "complexity":   complexity,
            "description":  profile.get("description", ""),
            "config_hint":  profile.get("config_hint", {}),
        })

    # Sort: eligible models by score desc, then complexity asc (parsimony)
    #       disqualified models at the end
    eligible     = [r for r in results if not r["disqualified"]]
    disqualified = [r for r in results if r["disqualified"]]

    eligible.sort(key=lambda r: (-r["score"], r["complexity"]))
    disqualified.sort(key=lambda r: r["model"])

    # Assign ranks and confidence
    ranked = []
    for rank, r in enumerate(eligible, 1):
        r["rank"]       = rank
        r["confidence"] = _confidence(r["score"])
        ranked.append(r)

    for r in disqualified:
        r["rank"]       = None
        r["confidence"] = "N/A"
        ranked.append(r)

    return ranked


# ─────────────────────────────────────────────────────────────────────────────
#  Utilities
# ─────────────────────────────────────────────────────────────────────────────
def _confidence(score: float) -> str:
    if score >= CONFIDENCE_HIGH_MIN:
        return "High"
    elif score >= CONFIDENCE_MEDIUM_MIN:
        return "Medium"
    return "Low"


def _human(condition: str) -> str:
    """Convert a condition string to a readable label."""
    mapping = {
        "autocorrelated":   "Series is autocorrelated",
        "seasonal":         "Series has seasonality",
        "has_exog":         "Has exogenous variables",
        "is_multivariate":  "Data is multivariate",
        "arch_effects":     "Volatility clustering present",
        "is_linear":        "Series is linear",
        "intermittent":     "Series is intermittent demand",
        "multi_seasonal":   "Multiple seasonal cycles present",
        "stationary":       "Series is stationary",
        "trend":            "Trend is present",
        "normal_residuals": "Residuals are normally distributed",
    }
    if condition.startswith("not_"):
        key = condition[4:]
        if "series_length==" in key:
            _, val = key.split("==")
            return f"Series length is not '{val}'"
        return f"NOT ({mapping.get(key, key)})"
    if "series_length==" in condition:
        _, val = condition.split("==")
        return f"Series length is '{val}'"
    return mapping.get(condition, condition)
