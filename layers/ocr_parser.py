from __future__ import annotations

"""
OCR Parser — Extracts structured lab values from Google OCR output.

Handles:
  - Fuzzy matching of test names to canonical names
  - Value + unit extraction via regex
  - Multi-panel, multi-page lab reports
"""
import json
import os
import re
from typing import Optional
from fuzzywuzzy import fuzz, process

from models.schemas import LabValue

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _load_field_mappings() -> dict:
    path = os.path.join(DATA_DIR, "ocr_field_mappings.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Build lookup caches at module load
_FIELD_MAPPINGS = _load_field_mappings()
_ALIAS_TO_CANONICAL = {}
_CANONICAL_NAMES = list(_FIELD_MAPPINGS.keys())

for canonical, info in _FIELD_MAPPINGS.items():
    _ALIAS_TO_CANONICAL[canonical.lower()] = canonical
    for alias in info.get("aliases", []):
        _ALIAS_TO_CANONICAL[alias.lower()] = canonical

# All known aliases for fuzzy matching
_ALL_ALIASES = list(_ALIAS_TO_CANONICAL.keys())

# Regex for extracting numeric values (handles decimals, <, >, ranges)
_VALUE_PATTERN = re.compile(
    r"[<>]?\s*(\d+(?:\.\d+)?)\s*(?:[-–]\s*\d+(?:\.\d+)?)?"
)

# Regex for extracting units
_UNIT_PATTERN = re.compile(
    r"(g/[dD][lL]|mg/[dD][lL]|mg/[lL]|mmol/[lL]|m[eE]q/[lL]|"
    r"U/[lL]|IU/[lL]|ng/m[lL]|pg/m[lL]|mIU/[lL]|uIU/m[lL]|"
    r"f[lL]|pg|umol/[lL]|x?10\^[0-9]+/[uU]?[lL]|"
    r"mm/hr|mm/1st\s*hr|seconds?|secs?|ratio|%|"
    r"mL/min/1\.73m2|thou/cumm|mill/cumm|lakhs/cumm|cells/cumm|"
    r"ng/[lL]|ug/[lL]|ug/m[lL]|mg/g)"
)


def resolve_canonical_name(raw_name: str) -> Optional[str]:
    """
    Resolve a raw OCR test name to its canonical name.
    Uses exact match first, then fuzzy matching.
    """
    cleaned = raw_name.strip().lower()

    # Exact match
    if cleaned in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[cleaned]

    # Fuzzy match with threshold
    result = process.extractOne(cleaned, _ALL_ALIASES, scorer=fuzz.token_sort_ratio)
    if result and result[1] >= 75:
        return _ALIAS_TO_CANONICAL[result[0]]

    return None


def extract_value(text: str) -> Optional[float]:
    """Extract a numeric value from text."""
    match = _VALUE_PATTERN.search(text)
    if match:
        try:
            return float(match.group(1))
        except (ValueError, IndexError):
            return None
    return None


def extract_unit(text: str, canonical_name: str = "") -> str:
    """Extract unit from text, falling back to default for the canonical name."""
    match = _UNIT_PATTERN.search(text)
    if match:
        return match.group(1)

    # Fallback to default unit from mappings
    if canonical_name and canonical_name in _FIELD_MAPPINGS:
        return _FIELD_MAPPINGS[canonical_name].get("default_unit", "")

    return ""


def parse_ocr_output(ocr_data: dict) -> list[LabValue]:
    """
    Parse Google OCR JSON output into structured LabValue objects.

    Supports two formats:
    1. Pre-structured: {"tests": [{"name": "...", "value": "...", "unit": "..."}, ...]}
    2. Raw text: {"text": "full OCR text block"}

    Returns list of LabValue objects.
    """
    lab_values = []

    # Format 1: Pre-structured (from a smart OCR post-processor)
    if "tests" in ocr_data:
        for test_entry in ocr_data["tests"]:
            name = test_entry.get("name", "")
            canonical = resolve_canonical_name(name)
            if not canonical:
                continue

            value = test_entry.get("value")
            if isinstance(value, str):
                value = extract_value(value)
            if value is None:
                continue

            unit = test_entry.get("unit", "")
            if not unit:
                unit = extract_unit(str(test_entry.get("value", "")), canonical)
            if not unit:
                unit = _FIELD_MAPPINGS.get(canonical, {}).get("default_unit", "")

            lab_values.append(LabValue(
                canonical_name=canonical,
                value=float(value),
                unit=unit,
                original_name=name,
            ))

    # Format 2: Raw text block
    elif "text" in ocr_data:
        lines = ocr_data["text"].split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            _parse_text_line(line, lab_values)

    # Format 3: Flat key-value (e.g. {"hemoglobin": 12.5, "creatinine": 1.2})
    elif all(isinstance(v, (int, float, str)) for v in ocr_data.values()
             if v is not None and not isinstance(v, (dict, list))):
        for key, val in ocr_data.items():
            if key.startswith("_"):
                continue
            canonical = resolve_canonical_name(key)
            if not canonical:
                continue
            if isinstance(val, str):
                val = extract_value(val)
            if val is None:
                continue
            unit = _FIELD_MAPPINGS.get(canonical, {}).get("default_unit", "")
            lab_values.append(LabValue(
                canonical_name=canonical,
                value=float(val),
                unit=unit,
                original_name=key,
            ))

    return lab_values


def _parse_text_line(line: str, lab_values: list):
    """
    Attempt to parse a single line of OCR text into a LabValue.
    Handles patterns like:
      "Hemoglobin    13.5   g/dL"
      "HbA1c: 8.2%"
      "S.Creatinine  1.3 mg/dL  (0.7 - 1.3)"
    """
    # Split on common delimiters
    parts = re.split(r"[:\t|]+", line, maxsplit=1)
    if len(parts) < 2:
        # Try splitting on multiple spaces
        parts = re.split(r"\s{2,}", line, maxsplit=1)

    if len(parts) < 2:
        return

    name_part = parts[0].strip()
    value_part = parts[1].strip()

    canonical = resolve_canonical_name(name_part)
    if not canonical:
        return

    value = extract_value(value_part)
    if value is None:
        return

    unit = extract_unit(value_part, canonical)
    if not unit:
        unit = _FIELD_MAPPINGS.get(canonical, {}).get("default_unit", "")

    # Avoid duplicates — keep latest
    for i, existing in enumerate(lab_values):
        if existing.canonical_name == canonical:
            lab_values[i] = LabValue(
                canonical_name=canonical,
                value=value,
                unit=unit,
                original_name=name_part,
            )
            return

    lab_values.append(LabValue(
        canonical_name=canonical,
        value=value,
        unit=unit,
        original_name=name_part,
    ))
