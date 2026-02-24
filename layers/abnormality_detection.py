from __future__ import annotations

"""
Layer 2 — Abnormality Detection

Detects deviations from normal for each lab parameter.
Produces an Abnormality Profile Matrix.
"""
from models.schemas import LabValue, AbnormalityFlag, AbnormalityStatus


def detect_abnormalities(
    state_vector: dict[str, LabValue],
) -> dict[str, AbnormalityFlag]:
    """
    Analyze each lab value against its reference range.

    Returns dict of parameter → AbnormalityFlag with:
      - status: critical_high/high/normal/low/critical_low
      - deviation_pct: percentage deviation from nearest boundary
    """
    profile = {}

    for param, lv in state_vector.items():
        if lv.ref_low is None or lv.ref_high is None:
            profile[param] = AbnormalityFlag(
                parameter=param,
                status=AbnormalityStatus.UNAVAILABLE,
                value=lv.value,
            )
            continue

        status = AbnormalityStatus.NORMAL
        deviation_pct = 0.0

        # Check critical thresholds first
        if lv.critical_high is not None and lv.value >= lv.critical_high:
            status = AbnormalityStatus.CRITICAL_HIGH
            if lv.ref_high > 0:
                deviation_pct = ((lv.value - lv.ref_high) / lv.ref_high) * 100
        elif lv.critical_low is not None and lv.value <= lv.critical_low:
            status = AbnormalityStatus.CRITICAL_LOW
            if lv.ref_low > 0:
                deviation_pct = ((lv.ref_low - lv.value) / lv.ref_low) * 100
            else:
                deviation_pct = 100.0
        elif lv.value > lv.ref_high:
            status = AbnormalityStatus.HIGH
            if lv.ref_high > 0:
                deviation_pct = ((lv.value - lv.ref_high) / lv.ref_high) * 100
        elif lv.value < lv.ref_low:
            status = AbnormalityStatus.LOW
            if lv.ref_low > 0:
                deviation_pct = ((lv.ref_low - lv.value) / lv.ref_low) * 100
            else:
                deviation_pct = 100.0

        profile[param] = AbnormalityFlag(
            parameter=param,
            status=status,
            value=lv.value,
            ref_low=lv.ref_low,
            ref_high=lv.ref_high,
            deviation_pct=abs(deviation_pct),
        )

    return profile
