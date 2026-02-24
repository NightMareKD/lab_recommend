from __future__ import annotations

"""
Layer 1 — Input Standardization

Normalizes units, resolves reference ranges by age/sex,
and builds a structured Patient State Vector.
"""
import json
import os
from typing import Optional

from models.schemas import LabValue, Demographics

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _load_json(filename: str) -> dict:
    path = os.path.join(DATA_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


_REFERENCE_RANGES = _load_json("reference_ranges.json")
_UNIT_CONVERSIONS = _load_json("unit_conversions.json")
_UNIT_ALIASES = _UNIT_CONVERSIONS.get("unit_aliases", {})


def normalize_unit(unit: str) -> str:
    """Normalize a unit string to its canonical form."""
    return _UNIT_ALIASES.get(unit, unit)


def convert_unit(value: float, from_unit: str, to_unit: str,
                 parameter: str = "") -> Optional[float]:
    """
    Convert a lab value from one unit to another.
    Returns None if conversion is not possible.
    """
    from_unit = normalize_unit(from_unit)
    to_unit = normalize_unit(to_unit)

    if from_unit == to_unit:
        return value

    # Try direct conversion key
    key = f"{from_unit}_to_{to_unit}"
    factor = _UNIT_CONVERSIONS.get(key)

    if factor is not None:
        if isinstance(factor, (int, float)):
            return value * factor
        elif isinstance(factor, dict) and parameter:
            # Parameter-specific conversion (e.g., glucose vs cholesterol mg/dL→mmol/L)
            param_factor = factor.get(parameter)
            if param_factor:
                return value * param_factor

    # Try reverse
    reverse_key = f"{to_unit}_to_{from_unit}"
    factor = _UNIT_CONVERSIONS.get(reverse_key)
    if factor is not None:
        if isinstance(factor, (int, float)) and factor != 0:
            return value / factor
        elif isinstance(factor, dict) and parameter:
            param_factor = factor.get(parameter)
            if param_factor and param_factor != 0:
                return value / param_factor

    return None


def resolve_reference_range(parameter: str, demographics: Demographics) -> dict:
    """
    Lookup reference range for a parameter given age/sex.
    Returns dict with low, high, critical_low, critical_high.
    """
    ref = _REFERENCE_RANGES.get(parameter, {})
    if not ref:
        return {}

    sex_key = "male" if demographics.sex.upper() == "M" else "female"

    # Try sex-specific range first
    if sex_key in ref:
        ranges = ref[sex_key]
    elif "default" in ref:
        ranges = ref["default"]
    else:
        return {}

    result = {
        "low": ranges.get("low"),
        "high": ranges.get("high"),
        "critical_low": ranges.get("critical_low"),
        "critical_high": ranges.get("critical_high"),
    }

    # Age-adjusted overrides (e.g., NT-proBNP)
    age_adjusted = ref.get("age_adjusted")
    if age_adjusted and demographics.age:
        if demographics.age < 50 and "lt_50" in age_adjusted:
            result["high"] = age_adjusted["lt_50"].get("high", result["high"])
        elif 50 <= demographics.age <= 75 and "50_75" in age_adjusted:
            result["high"] = age_adjusted["50_75"].get("high", result["high"])
        elif demographics.age > 75 and "gt_75" in age_adjusted:
            result["high"] = age_adjusted["gt_75"].get("high", result["high"])

    return result


def build_patient_state_vector(
    lab_values: list[LabValue],
    demographics: Demographics,
) -> dict[str, LabValue]:
    """
    Build a standardized patient state vector from parsed lab values.
    Normalizes units to canonical and attaches reference ranges.

    Returns: dict mapping canonical_name → enriched LabValue
    """
    state_vector = {}

    for lv in lab_values:
        param = lv.canonical_name
        ref = _REFERENCE_RANGES.get(param, {})
        expected_unit = ref.get("unit", "")

        # Normalize unit
        normalized_unit = normalize_unit(lv.unit)
        value = lv.value

        # Convert if needed
        if expected_unit and normalized_unit != expected_unit:
            converted = convert_unit(value, normalized_unit, expected_unit, param)
            if converted is not None:
                value = converted
                normalized_unit = expected_unit

        # Get reference ranges
        ranges = resolve_reference_range(param, demographics)

        state_vector[param] = LabValue(
            canonical_name=param,
            value=round(value, 4),
            unit=normalized_unit or expected_unit,
            original_name=lv.original_name,
            ref_low=ranges.get("low"),
            ref_high=ranges.get("high"),
            critical_low=ranges.get("critical_low"),
            critical_high=ranges.get("critical_high"),
        )

    return state_vector
