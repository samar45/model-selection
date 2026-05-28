"""
Translates a fingerprint dict (from AnalysisReport.to_dict()) into
numerical scores for every model using the model registry rules.

Scoring contract
----------------
  +20  per required condition met
  −∞   if any required condition NOT met             → disqualified
  −∞   if any disqualify condition IS met            → disqualified
  −∞   if n_obs < min_obs                            → disqualified
  +10  per preferred condition met
  − 5  per preferred condition not met
  − 3  per disliked condition met (soft penalty)
  Tiebreaker: lower complexity (parsimony) wins
"""
import logging
from typing import Any, Dict, List, Tuple

from ..config import (
    SCORE_REQUIRES_MET, SCORE_PREFERS_MET, SCORE_PREFERS_MISS,
    SCORE_DISQUALIFIED, CONFIDENCE_HIGH_MIN, CONFIDENCE_MEDIUM_MIN,
)
from .model_registry import MODEL_REGISTRY, _PERIOD

logger = logging.getLogger(__name__)
INF = float("inf")


def _eval_condition(condition: str, fp: Dict[str, Any]) -> bool:
    """
    Evaluate a condition string against the fingerprint dict.

    Patterns supported
    ------------------
    "key"                  → fp[key] is True
    "not_key"              → fp[key] is False
    "series_length==X"     → fp["series_length"] == X
    """
    if "series_length==" in condition:
        negated = condition.startswith("not_")
        cond    = condition.lstrip("not_")
        _, val  = cond.split("==")
        result  = fp["series_length"] == val.strip()
        return (not result) if negated else result

    if condition.startswith("not_"):
        return not bool(fp.get(condition[4:], False))

    return bool(fp.get(condition, False))


def score_model(
    model_name: str,
    profile:    Dict[str, Any],
    fp:         Dict[str, Any],
) -> Tuple[float, List[str], List[str], bool]:
    """
    Score a single model against the fingerprint.

    Returns
    -------
    (score, reasons, warnings, disqualified)
    """
    reasons:  List[str] = []
    warnings: List[str] = []
    score:    float     = 0.0
    period:   int       = fp.get("seasonality_period", 12)

    # ── min_obs check ─────────────────────────────────────────────────────
    min_obs = profile.get("min_obs", 0)
    if min_obs == _PERIOD:
        min_obs = 2 * period
    if fp.get("n_obs", 0) < min_obs:
        warnings.append(f"⚠ Requires ≥ {min_obs} obs (have {fp.get('n_obs', 0)})")
        return SCORE_DISQUALIFIED, reasons, warnings, True

    # ── disqualify conditions ─────────────────────────────────────────────
    for cond in profile.get("disqualify", []):
        if _eval_condition(cond, fp):
            warnings.append(f"✗ Disqualified: condition '{cond}' is true")
            return SCORE_DISQUALIFIED, reasons, warnings, True

    # ── required conditions ───────────────────────────────────────────────
    for cond in profile.get("requires", []):
        if _eval_condition(cond, fp):
            score += SCORE_REQUIRES_MET
            reasons.append(f"✓ Required: {cond}")
        else:
            warnings.append(f"✗ Missing required: {cond}")
            return SCORE_DISQUALIFIED, reasons, warnings, True

    # ── preferred conditions ──────────────────────────────────────────────
    for cond in profile.get("prefers", []):
        if _eval_condition(cond, fp):
            score += SCORE_PREFERS_MET
            reasons.append(f"+ Prefers: {cond}")
        else:
            score += SCORE_PREFERS_MISS

    # ── disliked conditions ───────────────────────────────────────────────
    for cond in profile.get("dislikes", []):
        if _eval_condition(cond, fp):
            score -= 3
            reasons.append(f"~ Dislikes: {cond}")

    return score, reasons, warnings, False


def score_all_models(fp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Score every model in the registry and return a ranked list.

    Parameters
    ----------
    fp : fingerprint dict (from AnalysisReport.to_dict())

    Returns
    -------
    List of dicts sorted by score descending (disqualified models last).
    """
    results = []
    for name, profile in MODEL_REGISTRY.items():
        score, reasons, warnings, disq = score_model(name, profile, fp)

        if not disq:
            if score >= CONFIDENCE_HIGH_MIN:
                confidence = "HIGH"
            elif score >= CONFIDENCE_MEDIUM_MIN:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"
        else:
            confidence = "DISQUALIFIED"

        results.append({
            "model":        name,
            "score":        score,
            "confidence":   confidence,
            "disqualified": disq,
            "reasons":      reasons,
            "warnings":     warnings,
            "description":  profile.get("description", ""),
            "config_hint":  profile.get("config_hint", {}),
            "complexity":   profile.get("complexity", 99),
            "rank":         0,
        })

    # Sort: eligible by (score desc, complexity asc), disqualified at end
    eligible   = [r for r in results if not r["disqualified"]]
    disqualified = [r for r in results if r["disqualified"]]
    eligible.sort(key=lambda r: (-r["score"], r["complexity"]))

    for i, r in enumerate(eligible, 1):
        r["rank"] = i
    for i, r in enumerate(disqualified, len(eligible) + 1):
        r["rank"] = i

    ranked = eligible + disqualified

    logger.info(
        "Scored %d models — eligible: %d, disqualified: %d",
        len(ranked), len(eligible), len(disqualified),
    )
    return ranked
