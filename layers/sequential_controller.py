from __future__ import annotations

"""
Layer 6 — Sequential Recommendation Controller

Manages iterative test recommendation:
  - Recommends highest-value tests
  - Re-evaluates after new results
  - Stops when diagnostic certainty is reached
"""
import math

from config import Config


def calculate_diagnostic_confidence(condition_probs: dict[str, float]) -> float:
    """
    Calculate overall diagnostic confidence.
    Based on max probability and entropy of the distribution.
    High confidence = one dominant condition with high probability.
    """
    if not condition_probs:
        return 0.0

    probs = list(condition_probs.values())
    max_prob = max(probs)

    # Normalized entropy (0 = certain, 1 = uniform)
    n = len(probs)
    if n <= 1:
        return max_prob

    entropy = 0.0
    for p in probs:
        if p > 0:
            entropy -= p * math.log2(p)

    max_entropy = math.log2(n)
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    # Confidence: weighted combination of max probability and certainty
    confidence = 0.6 * max_prob + 0.4 * (1.0 - normalized_entropy)
    return min(max(confidence, 0.0), 1.0)


def should_continue_testing(
    condition_probs: dict[str, float],
    iteration: int,
    recommended_tests: list,
    confidence: float = None,
) -> bool:
    """
    Determine if more testing is needed.

    Stopping conditions:
    1. Diagnostic confidence >= threshold
    2. Max iterations reached
    3. No more valuable tests available
    4. Entropy below threshold (distribution is peaked)
    """
    if confidence is None:
        confidence = calculate_diagnostic_confidence(condition_probs)

    # Stop condition 1: Confidence threshold
    if confidence >= Config.CONFIDENCE_THRESHOLD:
        return False

    # Stop condition 2: Max iterations
    if iteration >= Config.MAX_ITERATIONS:
        return False

    # Stop condition 3: No more tests to recommend
    if not recommended_tests:
        return False

    # Stop condition 4: All remaining tests have very low EDG
    if recommended_tests:
        max_edg = max(t.get("edg", 0) for t in recommended_tests)
        if max_edg < 0.05:
            return False

    return True


def get_recommendation_summary(
    condition_probs: dict[str, float],
    confidence: float,
    iteration: int,
) -> dict:
    """
    Generate a human-readable summary of the current diagnostic state.
    """
    # Sort conditions by probability
    sorted_conditions = sorted(
        condition_probs.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    # Top conditions (probability > 0.3)
    significant = [(c, p) for c, p in sorted_conditions if p > 0.3]
    possible = [(c, p) for c, p in sorted_conditions if 0.15 < p <= 0.3]

    condition_names = {
        "ACS": "Acute Coronary Syndrome",
        "STEMI": "ST-Elevation Myocardial Infarction",
        "NSTEMI": "Non-ST-Elevation Myocardial Infarction",
        "chronic_cad": "Chronic Coronary Artery Disease",
        "HFrEF": "Heart Failure with Reduced Ejection Fraction",
        "HFpEF": "Heart Failure with Preserved Ejection Fraction",
        "atrial_fibrillation": "Atrial Fibrillation",
        "ventricular_arrhythmia": "Ventricular Arrhythmia",
        "hypertensive_hd": "Hypertensive Heart Disease",
        "PE_risk": "Pulmonary Embolism Risk",
        "infective_endocarditis": "Infective Endocarditis",
        "myocarditis": "Myocarditis / Pericarditis",
        "cardiac_tamponade": "Cardiac Tamponade / Effusion",
        "aortic_risk": "Aortic Aneurysm / Dissection Risk",
        "valvular_hd": "Valvular Heart Disease",
        "cardiomyopathy": "Cardiomyopathy",
        "PAD": "Peripheral Arterial Disease",
        "microvascular": "Microvascular Disease",
    }

    return {
        "iteration": iteration,
        "confidence_level": round(confidence, 4),
        "confidence_category": (
            "HIGH" if confidence >= 0.85
            else "MODERATE" if confidence >= 0.6
            else "LOW"
        ),
        "significant_conditions": [
            {
                "code": c,
                "name": condition_names.get(c, c),
                "probability": round(p, 4),
            }
            for c, p in significant
        ],
        "possible_conditions": [
            {
                "code": c,
                "name": condition_names.get(c, c),
                "probability": round(p, 4),
            }
            for c, p in possible
        ],
        "total_conditions_evaluated": len(condition_probs),
    }
