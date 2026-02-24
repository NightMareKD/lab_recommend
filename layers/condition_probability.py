from __future__ import annotations

"""
Layer 4 — Cardiac Condition Probability Engine

Hybrid: rule-based core + lightweight logistic regression.
Estimates probability for 18 cardiac conditions.
"""
import json
import os
import math

from models.schemas import AbnormalityFlag, AbnormalityStatus, CrossOrganRisk

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _load_json(filename: str) -> dict:
    path = os.path.join(DATA_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


_CONDITION_RULES = _load_json("condition_rules.json")
_CONDITION_WEIGHTS = _load_json("condition_weights.json")

# All target conditions
CONDITIONS = [
    "ACS", "STEMI", "NSTEMI", "chronic_cad",
    "HFrEF", "HFpEF",
    "atrial_fibrillation", "ventricular_arrhythmia",
    "hypertensive_hd", "PE_risk",
    "infective_endocarditis", "myocarditis",
    "cardiac_tamponade", "aortic_risk",
    "valvular_hd", "cardiomyopathy",
    "PAD", "microvascular",
]


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    else:
        ex = math.exp(x)
        return ex / (1.0 + ex)


def _evaluate_rule_condition(logic: str,
                              abnormality_profile: dict[str, AbnormalityFlag]) -> bool:
    """
    Evaluate a rule logic string against the abnormality profile.

    Supports:
      - param.high, param.low, param.critical_high, param.critical_low
      - AND, OR, NOT operators
    """
    # Tokenize
    tokens = logic.replace("(", " ( ").replace(")", " ) ").split()

    def _evaluate_token(token: str) -> bool:
        if "." not in token:
            return False
        parts = token.split(".")
        if len(parts) != 2:
            return False
        param, expected_status = parts

        flag = abnormality_profile.get(param)
        if not flag:
            return False

        status_map = {
            "high": (AbnormalityStatus.HIGH, AbnormalityStatus.CRITICAL_HIGH),
            "low": (AbnormalityStatus.LOW, AbnormalityStatus.CRITICAL_LOW),
            "critical_high": (AbnormalityStatus.CRITICAL_HIGH,),
            "critical_low": (AbnormalityStatus.CRITICAL_LOW,),
            "normal": (AbnormalityStatus.NORMAL,),
        }

        expected = status_map.get(expected_status, ())
        return flag.status in expected

    # Simple recursive descent parser for AND/OR/NOT
    idx = 0

    def _parse_expr() -> bool:
        nonlocal idx
        result = _parse_term()
        while idx < len(tokens) and tokens[idx] == "OR":
            idx += 1
            right = _parse_term()
            result = result or right
        return result

    def _parse_term() -> bool:
        nonlocal idx
        result = _parse_factor()
        while idx < len(tokens) and tokens[idx] == "AND":
            idx += 1
            right = _parse_factor()
            result = result and right
        return result

    def _parse_factor() -> bool:
        nonlocal idx
        if idx >= len(tokens):
            return False

        if tokens[idx] == "NOT":
            idx += 1
            return not _parse_factor()
        elif tokens[idx] == "(":
            idx += 1
            result = _parse_expr()
            if idx < len(tokens) and tokens[idx] == ")":
                idx += 1
            return result
        else:
            token = tokens[idx]
            idx += 1
            return _evaluate_token(token)

    try:
        return _parse_expr()
    except (IndexError, RecursionError):
        return False


def _compute_rule_bonuses(
    abnormality_profile: dict[str, AbnormalityFlag],
) -> dict[str, float]:
    """Evaluate all rules and sum bonuses per condition."""
    bonuses = {c: 0.0 for c in CONDITIONS}

    for rule in _CONDITION_RULES.get("rules", []):
        condition = rule["condition"]
        logic = rule["logic"]
        bonus = rule["bonus"]

        if _evaluate_rule_condition(logic, abnormality_profile):
            bonuses[condition] = bonuses.get(condition, 0.0) + bonus

    return bonuses


def _compute_ml_scores(
    abnormality_profile: dict[str, AbnormalityFlag],
    state_vector: dict,
) -> dict[str, float]:
    """
    Compute ML-based logistic regression scores.

    For each condition:
      score = bias + Σ(feature_value * weight)
    where feature_value is the normalized deviation.
    """
    scores = {}

    for condition in CONDITIONS:
        weights_info = _CONDITION_WEIGHTS.get(condition)
        if not weights_info:
            scores[condition] = 0.0
            continue

        bias = weights_info.get("bias", 0.0)
        weights = weights_info.get("weights", {})

        score = bias
        for param, weight in weights.items():
            flag = abnormality_profile.get(param)
            if not flag or flag.status == AbnormalityStatus.UNAVAILABLE:
                continue

            # Compute normalized feature value based on deviation
            if flag.status == AbnormalityStatus.NORMAL:
                # Normal values still contribute slightly if weight is negative
                # (e.g., low HDL is protective, so normal HDL has some value)
                feature_val = 0.0
            elif flag.status in (AbnormalityStatus.HIGH, AbnormalityStatus.CRITICAL_HIGH):
                # Positive deviation scaled
                feature_val = min(flag.deviation_pct / 100.0, 2.0)
                if flag.status == AbnormalityStatus.CRITICAL_HIGH:
                    feature_val = max(feature_val, 1.5)
            elif flag.status in (AbnormalityStatus.LOW, AbnormalityStatus.CRITICAL_LOW):
                # Negative deviation — for weights expecting low values
                feature_val = -min(flag.deviation_pct / 100.0, 2.0)
                if flag.status == AbnormalityStatus.CRITICAL_LOW:
                    feature_val = min(feature_val, -1.5)
            else:
                feature_val = 0.0

            score += feature_val * weight

        scores[condition] = score

    return scores


def _apply_cross_organ_boost(
    probabilities: dict[str, float],
    risk_entries: list[CrossOrganRisk],
) -> dict[str, float]:
    """Boost condition probabilities based on cross-organ risk mappings."""
    boosted = dict(probabilities)

    for entry in risk_entries:
        for condition in entry.conditions_affected:
            if condition in boosted:
                # Additive boost proportional to risk score (small, to avoid over-inflation)
                boost = entry.risk_score * 0.1
                boosted[condition] = min(boosted[condition] + boost, 0.99)

    return boosted


def estimate_condition_probabilities(
    abnormality_profile: dict[str, AbnormalityFlag],
    state_vector: dict,
    risk_entries: list[CrossOrganRisk],
) -> dict[str, float]:
    """
    Estimate probability for each cardiac condition.

    Combines:
    1. ML logistic regression scores
    2. Rule-based bonuses
    3. Cross-organ risk boosts

    Returns: dict of condition → probability [0, 1]
    """
    # Step 1: ML scores
    ml_scores = _compute_ml_scores(abnormality_profile, state_vector)

    # Step 2: Rule bonuses
    rule_bonuses = _compute_rule_bonuses(abnormality_profile)

    # Step 3: Combine and apply sigmoid
    probabilities = {}
    for condition in CONDITIONS:
        combined = ml_scores.get(condition, 0.0) + rule_bonuses.get(condition, 0.0)
        probabilities[condition] = _sigmoid(combined)

    # Step 4: Cross-organ boost
    probabilities = _apply_cross_organ_boost(probabilities, risk_entries)

    return probabilities
