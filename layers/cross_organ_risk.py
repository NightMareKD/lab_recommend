from __future__ import annotations

"""
Layer 3 — Cross-Organ Risk Mapping (Research Novelty Layer)

Maps non-cardiac abnormalities to cardiovascular impact pathways
using an evidence-based knowledge matrix.
"""
import json
import os

from models.schemas import AbnormalityFlag, AbnormalityStatus, CrossOrganRisk

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _load_cross_organ_matrix() -> list:
    path = os.path.join(DATA_DIR, "cross_organ_matrix.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("mappings", [])


_MATRIX = _load_cross_organ_matrix()


def _matches_direction(status: AbnormalityStatus, direction: str) -> bool:
    """Check if an abnormality status matches the expected direction."""
    if direction == "high":
        return status in (AbnormalityStatus.HIGH, AbnormalityStatus.CRITICAL_HIGH)
    elif direction == "low":
        return status in (AbnormalityStatus.LOW, AbnormalityStatus.CRITICAL_LOW)
    return False


def map_to_cardiac_risk(
    abnormality_profile: dict[str, AbnormalityFlag],
) -> tuple[list[CrossOrganRisk], dict[str, float]]:
    """
    Map abnormal parameters to cardiovascular risk pathways.

    Returns:
      - List of individual CrossOrganRisk entries (for explainability)
      - Aggregated cardiovascular risk vector by pathway
    """
    risk_entries = []
    pathway_scores = {}

    for mapping in _MATRIX:
        param = mapping["parameter"]
        direction = mapping["direction"]

        # Check if this parameter is abnormal in the expected direction
        flag = abnormality_profile.get(param)
        if not flag:
            continue
        if not _matches_direction(flag.status, direction):
            continue

        # Calculate risk score: base_weight × severity_modifier
        base_weight = mapping["weight"]
        # Severity modifier: scale by deviation percentage (capped at 2x)
        severity = min(flag.deviation_pct / 50.0, 2.0) if flag.deviation_pct > 0 else 0.5
        # Critical values get extra boost
        if flag.status in (AbnormalityStatus.CRITICAL_HIGH, AbnormalityStatus.CRITICAL_LOW):
            severity = max(severity, 1.5)

        risk_score = base_weight * severity
        risk_score = min(risk_score, 1.0)  # Cap at 1.0

        pathway = mapping["pathway"]
        conditions = mapping.get("conditions_affected", [])

        risk_entries.append(CrossOrganRisk(
            parameter=param,
            organ=mapping["organ"],
            pathway=pathway,
            risk_score=risk_score,
            conditions_affected=conditions,
        ))

        # Aggregate by pathway — take max if multiple params contribute
        current = pathway_scores.get(pathway, 0.0)
        pathway_scores[pathway] = max(current, risk_score)

    return risk_entries, pathway_scores
