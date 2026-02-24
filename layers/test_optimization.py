from __future__ import annotations

"""
Layer 5 — Minimal Test Optimization

Finds the fewest tests needed to resolve diagnostic uncertainty.
Ranks by Expected Diagnostic Gain (EDG).
No budget constraints — optimizes purely for minimum test count.
"""
import json
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _load_json(filename: str) -> dict:
    path = os.path.join(DATA_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


_TEST_SENSITIVITY = _load_json("test_diagnostic_value.json")

# Tests that provide redundant info if another is already done
_REDUNDANCY_MAP = {
    "troponin_t": ["troponin_i"],
    "troponin_i": ["troponin_t"],
    "bnp": ["nt_probnp"],
    "nt_probnp": ["bnp"],
    "crp": ["hs_crp"],
    "hs_crp": ["crp"],
    "total_cholesterol": ["ldl", "hdl"],  # partial redundancy
    "fasting_blood_sugar": ["hba1c"],     # partial redundancy
    "random_blood_sugar": ["fasting_blood_sugar", "hba1c"],
    "blood_urea": ["creatinine", "egfr"],
    "free_t3": ["free_t4", "tsh"],
    "pt": ["inr"],
    "inr": ["pt"],
}

# Tests that naturally come as panels
_PANEL_GROUPS = {
    "lipid_panel": ["total_cholesterol", "ldl", "hdl", "triglycerides", "vldl"],
    "renal_panel": ["creatinine", "blood_urea", "egfr", "sodium", "potassium"],
    "liver_panel": ["alt", "ast", "alp", "total_bilirubin", "direct_bilirubin", "albumin", "total_protein"],
    "cardiac_markers": ["troponin_i", "ck_mb", "bnp", "myoglobin"],
    "thyroid_panel": ["tsh", "free_t3", "free_t4"],
    "coagulation": ["pt", "inr", "aptt", "d_dimer", "fibrinogen"],
    "cbc": ["hemoglobin", "hematocrit", "rbc", "wbc", "platelets", "mcv", "mch", "mchc"],
    "electrolytes": ["sodium", "potassium", "calcium", "magnesium", "chloride"],
    "inflammatory": ["crp", "esr", "procalcitonin"],
}


def calculate_edg(
    test_name: str,
    condition_probs: dict[str, float],
) -> float:
    """
    Calculate Expected Diagnostic Gain for a test.
    EDG = Σ(P(condition_i) × sensitivity(test, condition_i))
    """
    sensitivities = _TEST_SENSITIVITY.get(test_name, {})
    if isinstance(sensitivities, str):
        return 0.0  # Skip meta fields

    edg = 0.0
    for condition, prob in condition_probs.items():
        sensitivity = sensitivities.get(condition, 0.0)
        edg += prob * sensitivity

    return edg


def _is_redundant(test: str, already_done: list[str]) -> bool:
    """Check if a test is redundant given already-done tests."""
    redundant_with = _REDUNDANCY_MAP.get(test, [])
    return any(done in redundant_with for done in already_done)


def _check_panel_suggestion(
    ranked_tests: list[str],
    already_done: list[str],
) -> list[str]:
    """
    If multiple tests from a panel are recommended,
    suggest the full panel instead (more efficient).
    """
    suggested_panels = []

    for panel_name, panel_tests in _PANEL_GROUPS.items():
        # Count how many panel tests are in ranked suggestions
        needed = [t for t in ranked_tests if t in panel_tests and t not in already_done]
        done_from_panel = [t for t in panel_tests if t in already_done]

        # If ≥40% of remaining panel tests are needed, suggest full panel
        remaining = len(panel_tests) - len(done_from_panel)
        if remaining > 0 and len(needed) / remaining >= 0.4:
            # Add missing panel tests that aren't already done
            for pt in panel_tests:
                if pt not in already_done and pt not in ranked_tests:
                    suggested_panels.append(pt)

    return suggested_panels


def rank_tests(
    condition_probs: dict[str, float],
    already_done: list[str],
    max_tests: int = 5,
) -> list[dict]:
    """
    Rank available tests by Expected Diagnostic Gain.

    Args:
        condition_probs: Current condition probability vector
        already_done: Tests already performed
        max_tests: Maximum number of tests to recommend

    Returns:
        List of test recommendations sorted by EDG (descending)
    """
    candidates = []

    for test_name in _TEST_SENSITIVITY:
        if test_name.startswith("_"):
            continue
        if test_name in already_done:
            continue
        if _is_redundant(test_name, already_done):
            continue

        edg = calculate_edg(test_name, condition_probs)
        if edg <= 0.001:
            continue

        # Build justification
        sensitivities = _TEST_SENSITIVITY.get(test_name, {})
        top_conditions = sorted(
            [(c, p, sensitivities.get(c, 0))
             for c, p in condition_probs.items()
             if sensitivities.get(c, 0) > 0],
            key=lambda x: x[1] * x[2],
            reverse=True,
        )[:3]

        justification_parts = []
        conditions_resolved = []
        for cond, prob, sens in top_conditions:
            justification_parts.append(
                f"{cond} (P={prob:.2f}, sensitivity={sens:.0%})"
            )
            conditions_resolved.append(cond)

        justification = f"Resolves: {'; '.join(justification_parts)}"

        candidates.append({
            "test_name": test_name,
            "edg": edg,
            "justification": justification,
            "conditions_resolved": conditions_resolved,
        })

    # Sort by EDG (highest first)
    candidates.sort(key=lambda x: x["edg"], reverse=True)

    # Check for panel suggestions
    ranked_names = [c["test_name"] for c in candidates[:max_tests]]
    panel_additions = _check_panel_suggestion(ranked_names, already_done)
    for pa in panel_additions:
        edg = calculate_edg(pa, condition_probs)
        if edg > 0.001:
            candidates.append({
                "test_name": pa,
                "edg": edg,
                "justification": "Part of recommended panel",
                "conditions_resolved": [],
            })

    # Re-sort and truncate
    candidates.sort(key=lambda x: x["edg"], reverse=True)

    # Add priority
    result = []
    for i, c in enumerate(candidates[:max_tests]):
        result.append({
            "test": c["test_name"],
            "edg": round(c["edg"], 4),
            "priority": i + 1,
            "justification": c["justification"],
            "conditions_resolved": c["conditions_resolved"],
        })

    return result


# ────────────── Demographic Risk Profiles ──────────────

_DEMOGRAPHIC_RISK = {
    "M_50+": {
        "high_risk": ["ACS", "chronic_cad", "HFrEF", "PAD", "hypertensive_hd"],
        "priority_panels": ["cardiac_markers", "lipid_panel", "renal_panel"],
        "priority_tests": ["troponin_i", "bnp", "hba1c", "hs_crp", "d_dimer"],
    },
    "F_50+": {
        "high_risk": ["HFpEF", "atrial_fibrillation", "hypertensive_hd", "microvascular", "chronic_cad"],
        "priority_panels": ["lipid_panel", "thyroid_panel", "renal_panel"],
        "priority_tests": ["nt_probnp", "tsh", "hba1c", "hs_crp", "homocysteine"],
    },
    "M_<50": {
        "high_risk": ["myocarditis", "ventricular_arrhythmia", "ACS", "cardiomyopathy"],
        "priority_panels": ["cardiac_markers", "cbc", "electrolytes"],
        "priority_tests": ["troponin_i", "crp", "potassium", "magnesium", "ck_mb"],
    },
    "F_<50": {
        "high_risk": ["myocarditis", "atrial_fibrillation", "PE_risk", "valvular_hd"],
        "priority_panels": ["thyroid_panel", "cbc", "inflammatory"],
        "priority_tests": ["tsh", "d_dimer", "crp", "hemoglobin", "esr"],
    },
}


def recommend_initial_tests(
    demographics: dict,
    max_tests: int = 8,
) -> dict:
    """
    Recommend an initial screening test set when NO lab data is available.

    Strategy:
    1. Use demographic risk profile (age/sex) to weight conditions
    2. Score every test by broad-spectrum diagnostic coverage
    3. Group into logical panels for efficient ordering

    Args:
        demographics: {"age": int, "sex": "M"|"F"}
        max_tests: Maximum individual tests to return

    Returns:
        Dict with recommended panels + individual tests + reasoning
    """
    age = demographics.get("age", 50)
    sex = demographics.get("sex", "M").upper()

    # Select demographic risk profile
    if sex == "M" and age >= 50:
        profile_key = "M_50+"
    elif sex == "F" and age >= 50:
        profile_key = "F_50+"
    elif sex == "M":
        profile_key = "M_<50"
    else:
        profile_key = "F_<50"

    profile = _DEMOGRAPHIC_RISK[profile_key]
    high_risk_conditions = profile["high_risk"]
    priority_panels = profile["priority_panels"]
    priority_tests = profile["priority_tests"]

    # Build condition priors: higher base for demographically likely conditions
    from layers.condition_probability import CONDITIONS
    condition_priors = {}
    for c in CONDITIONS:
        if c in high_risk_conditions:
            condition_priors[c] = 0.15   # elevated prior
        else:
            condition_priors[c] = 0.05   # base prior (uniform)

    # Score every test using prior-weighted EDG
    test_scores = []
    for test_name in _TEST_SENSITIVITY:
        if test_name.startswith("_"):
            continue
        edg = calculate_edg(test_name, condition_priors)
        # Bonus for priority tests
        if test_name in priority_tests:
            edg *= 1.5
        if edg > 0.001:
            sensitivities = _TEST_SENSITIVITY.get(test_name, {})
            coverage = sum(1 for c in CONDITIONS if sensitivities.get(c, 0) > 0.3)
            test_scores.append({
                "test": test_name,
                "edg": round(edg, 4),
                "coverage": coverage,
            })

    test_scores.sort(key=lambda x: x["edg"], reverse=True)

    # Build recommended panels
    panels = []
    panel_tests_flat = set()
    for panel_name in priority_panels:
        tests_in_panel = _PANEL_GROUPS.get(panel_name, [])
        panels.append({
            "panel_name": panel_name,
            "tests": tests_in_panel,
            "reasoning": f"Recommended for {profile_key.replace('_', ' ')} cardiac screening",
        })
        panel_tests_flat.update(tests_in_panel)

    # Add individual tests not covered by panels
    individual = []
    for ts in test_scores:
        if ts["test"] not in panel_tests_flat:
            individual.append(ts)
        if len(individual) >= max_tests:
            break

    # Baseline panels EVERY patient should get
    baseline_panels = []
    for bp in ["cbc", "renal_panel", "lipid_panel"]:
        if bp not in priority_panels:
            baseline_panels.append({
                "panel_name": bp,
                "tests": _PANEL_GROUPS.get(bp, []),
                "reasoning": "Baseline screening panel",
            })

    return {
        "scenario": "no_labs",
        "demographic_profile": profile_key,
        "high_risk_conditions": high_risk_conditions,
        "recommended_panels": panels + baseline_panels,
        "additional_individual_tests": individual,
        "total_unique_tests": len(
            panel_tests_flat | {t["test"] for t in individual}
        ),
        "reasoning": (
            f"Based on demographic profile ({sex}, age {age}), "
            f"prioritizing screening for: {', '.join(high_risk_conditions)}. "
            f"Recommended panels cover broad cardiac risk assessment."
        ),
    }
