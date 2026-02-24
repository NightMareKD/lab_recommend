"""
Tests for all engine layers and integrated pipeline.
"""
import json
import os
import sys
import pytest

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from models.schemas import Demographics, LabValue, AbnormalityStatus
from layers.ocr_parser import parse_ocr_output, resolve_canonical_name
from layers.input_standardization import (
    build_patient_state_vector,
    normalize_unit,
    resolve_reference_range,
)
from layers.abnormality_detection import detect_abnormalities
from layers.cross_organ_risk import map_to_cardiac_risk
from layers.condition_probability import estimate_condition_probabilities, CONDITIONS
from layers.test_optimization import rank_tests
from layers.sequential_controller import (
    calculate_diagnostic_confidence,
    should_continue_testing,
)


# ─────────────────── Fixtures ───────────────────

@pytest.fixture
def sample_demographics():
    return Demographics(age=58, sex="M")


@pytest.fixture
def sample_ocr_data():
    test_dir = os.path.dirname(__file__)
    with open(os.path.join(test_dir, "sample_ocr_output.json"), "r") as f:
        return json.load(f)


@pytest.fixture
def simple_lab_values():
    return {
        "hemoglobin": 10.2,
        "creatinine": 2.1,
        "hba1c": 8.2,
        "ldl": 175,
        "potassium": 5.8,
    }


# ─────────────────── OCR Parser Tests ───────────────────

class TestOCRParser:
    def test_resolve_exact_match(self):
        assert resolve_canonical_name("Hemoglobin") == "hemoglobin"
        assert resolve_canonical_name("HbA1c") == "hba1c"
        assert resolve_canonical_name("S.Creatinine") == "creatinine"

    def test_resolve_fuzzy_match(self):
        assert resolve_canonical_name("Hb A1c") == "hba1c"
        assert resolve_canonical_name("LDL Cholesterol") == "ldl"

    def test_resolve_unknown(self):
        result = resolve_canonical_name("xyz_unknown_test_12345")
        assert result is None

    def test_parse_structured_ocr(self, sample_ocr_data):
        values = parse_ocr_output(sample_ocr_data)
        assert len(values) > 0
        names = [v.canonical_name for v in values]
        assert "hemoglobin" in names
        assert "creatinine" in names
        assert "hba1c" in names

    def test_parse_flat_dict(self, simple_lab_values):
        values = parse_ocr_output(simple_lab_values)
        assert len(values) == 5
        names = [v.canonical_name for v in values]
        assert "hemoglobin" in names


# ─────────────────── Layer 1: Input Standardization ───────────────────

class TestInputStandardization:
    def test_normalize_unit(self):
        assert normalize_unit("g/dl") == "g/dL"
        assert normalize_unit("mg/dl") == "mg/dL"
        assert normalize_unit("g/dL") == "g/dL"

    def test_resolve_reference_range_male(self, sample_demographics):
        ref = resolve_reference_range("hemoglobin", sample_demographics)
        assert ref["low"] == 13.0
        assert ref["high"] == 17.0

    def test_resolve_reference_range_female(self):
        demo = Demographics(age=45, sex="F")
        ref = resolve_reference_range("hemoglobin", demo)
        assert ref["low"] == 12.0
        assert ref["high"] == 15.5

    def test_build_state_vector(self, sample_demographics, simple_lab_values):
        lab_values = parse_ocr_output(simple_lab_values)
        vector = build_patient_state_vector(lab_values, sample_demographics)
        assert "hemoglobin" in vector
        assert vector["hemoglobin"].ref_low is not None


# ─────────────────── Layer 2: Abnormality Detection ───────────────────

class TestAbnormalityDetection:
    def test_detect_high(self, sample_demographics, simple_lab_values):
        lab_values = parse_ocr_output(simple_lab_values)
        vector = build_patient_state_vector(lab_values, sample_demographics)
        profile = detect_abnormalities(vector)

        assert profile["creatinine"].status in (
            AbnormalityStatus.HIGH,
            AbnormalityStatus.CRITICAL_HIGH,
        )
        assert profile["hba1c"].status in (
            AbnormalityStatus.HIGH,
            AbnormalityStatus.CRITICAL_HIGH,
        )

    def test_detect_low(self, sample_demographics):
        lab_values = parse_ocr_output({"hemoglobin": 10.2})
        vector = build_patient_state_vector(lab_values, sample_demographics)
        profile = detect_abnormalities(vector)
        assert profile["hemoglobin"].status == AbnormalityStatus.LOW

    def test_deviation_percentage(self, sample_demographics):
        lab_values = parse_ocr_output({"ldl": 200})
        vector = build_patient_state_vector(lab_values, sample_demographics)
        profile = detect_abnormalities(vector)
        assert profile["ldl"].deviation_pct > 0


# ─────────────────── Layer 3: Cross-Organ Risk ───────────────────

class TestCrossOrganRisk:
    def test_maps_abnormalities_to_risk(self, sample_demographics, simple_lab_values):
        lab_values = parse_ocr_output(simple_lab_values)
        vector = build_patient_state_vector(lab_values, sample_demographics)
        profile = detect_abnormalities(vector)
        entries, pathways = map_to_cardiac_risk(profile)

        assert len(entries) > 0
        assert len(pathways) > 0

    def test_normal_values_no_risk(self, sample_demographics):
        lab_values = parse_ocr_output({"hemoglobin": 15.0, "potassium": 4.5})
        vector = build_patient_state_vector(lab_values, sample_demographics)
        profile = detect_abnormalities(vector)
        entries, pathways = map_to_cardiac_risk(profile)

        assert len(entries) == 0


# ─────────────────── Layer 4: Condition Probability ───────────────────

class TestConditionProbability:
    def test_probabilities_in_range(self, sample_demographics, simple_lab_values):
        lab_values = parse_ocr_output(simple_lab_values)
        vector = build_patient_state_vector(lab_values, sample_demographics)
        profile = detect_abnormalities(vector)
        entries, _ = map_to_cardiac_risk(profile)
        probs = estimate_condition_probabilities(profile, vector, entries)

        for condition, prob in probs.items():
            assert 0 <= prob <= 1, f"{condition}: {prob} out of range"

    def test_all_conditions_present(self, sample_demographics, simple_lab_values):
        lab_values = parse_ocr_output(simple_lab_values)
        vector = build_patient_state_vector(lab_values, sample_demographics)
        profile = detect_abnormalities(vector)
        entries, _ = map_to_cardiac_risk(profile)
        probs = estimate_condition_probabilities(profile, vector, entries)

        for cond in CONDITIONS:
            assert cond in probs, f"Missing condition: {cond}"

    def test_abnormal_increases_probability(self, sample_demographics):
        # Normal values
        normal = parse_ocr_output({"hemoglobin": 15, "creatinine": 1.0})
        nv = build_patient_state_vector(normal, sample_demographics)
        np_ = detect_abnormalities(nv)
        ne, _ = map_to_cardiac_risk(np_)
        normal_probs = estimate_condition_probabilities(np_, nv, ne)

        # Abnormal values
        abnormal = parse_ocr_output({"hemoglobin": 7, "creatinine": 4.0})
        av = build_patient_state_vector(abnormal, sample_demographics)
        ap = detect_abnormalities(av)
        ae, _ = map_to_cardiac_risk(ap)
        abnormal_probs = estimate_condition_probabilities(ap, av, ae)

        # HF probability should be higher with low Hb + high creatinine
        assert abnormal_probs["HFrEF"] > normal_probs["HFrEF"]


# ─────────────────── Layer 5: Test Optimization ───────────────────

class TestTestOptimization:
    def test_ranks_tests(self, sample_demographics, simple_lab_values):
        lab_values = parse_ocr_output(simple_lab_values)
        vector = build_patient_state_vector(lab_values, sample_demographics)
        profile = detect_abnormalities(vector)
        entries, _ = map_to_cardiac_risk(profile)
        probs = estimate_condition_probabilities(profile, vector, entries)

        done = list(simple_lab_values.keys())
        tests = rank_tests(probs, done, max_tests=5)

        assert len(tests) > 0
        assert tests[0]["priority"] == 1
        # Should not recommend already-done tests
        for t in tests:
            assert t["test"] not in done

    def test_no_tests_if_all_done(self, sample_demographics):
        lab_values = parse_ocr_output({"hemoglobin": 15})
        vector = build_patient_state_vector(lab_values, sample_demographics)
        profile = detect_abnormalities(vector)
        entries, _ = map_to_cardiac_risk(profile)
        probs = estimate_condition_probabilities(profile, vector, entries)

        # Mark everything as done
        from layers.test_optimization import _TEST_SENSITIVITY
        all_tests = [t for t in _TEST_SENSITIVITY if not t.startswith("_")]
        tests = rank_tests(probs, all_tests)
        assert len(tests) == 0


# ─────────────────── Layer 6: Sequential Controller ───────────────────

class TestSequentialController:
    def test_confidence_range(self, sample_demographics, simple_lab_values):
        lab_values = parse_ocr_output(simple_lab_values)
        vector = build_patient_state_vector(lab_values, sample_demographics)
        profile = detect_abnormalities(vector)
        entries, _ = map_to_cardiac_risk(profile)
        probs = estimate_condition_probabilities(profile, vector, entries)

        confidence = calculate_diagnostic_confidence(probs)
        assert 0 <= confidence <= 1

    def test_should_stop_high_confidence(self):
        probs = {"ACS": 0.95, "HFrEF": 0.01, "chronic_cad": 0.01}
        assert not should_continue_testing(probs, 1, [{"edg": 0.5}])

    def test_should_continue_low_confidence(self):
        probs = {c: 0.1 for c in CONDITIONS}
        assert should_continue_testing(probs, 1, [{"edg": 0.5}])

    def test_should_stop_max_iterations(self):
        probs = {c: 0.2 for c in CONDITIONS}
        assert not should_continue_testing(probs, 100, [{"edg": 0.5}])


# ─────────────────── Integration Test ───────────────────

class TestEngineIntegration:
    def test_full_pipeline(self, sample_ocr_data, sample_demographics):
        from services.engine import CardiacLabEngine
        engine = CardiacLabEngine()

        result = engine.analyze_initial(
            ocr_data=sample_ocr_data,
            demographics={"age": 58, "sex": "M"},
        )

        assert "session_id" in result
        assert "condition_probabilities" in result
        assert "recommended_tests" in result
        assert "abnormality_profile" in result
        assert "cardiovascular_risk_vector" in result
        assert "diagnostic_confidence" in result
        assert isinstance(result["should_continue"], bool)

        # All 18 conditions should be present
        for cond in CONDITIONS:
            assert cond in result["condition_probabilities"]

    def test_sequential_update(self, sample_ocr_data):
        from services.engine import CardiacLabEngine
        engine = CardiacLabEngine()

        # Initial analysis
        result1 = engine.analyze_initial(
            ocr_data=sample_ocr_data,
            demographics={"age": 58, "sex": "M"},
        )
        session_id = result1["session_id"]

        # Update with new results
        new_data = {
            "tests": [
                {"name": "Troponin I", "value": "0.08", "unit": "ng/mL"},
                {"name": "BNP", "value": "450", "unit": "pg/mL"},
            ]
        }
        result2 = engine.analyze_update(session_id, new_data)

        assert result2["iteration"] == 2
        assert "troponin_i" in result2["tests_already_done"]
        assert "bnp" in result2["tests_already_done"]

    def test_direct_lab_values(self):
        from services.engine import CardiacLabEngine
        engine = CardiacLabEngine()

        result = engine.analyze_initial(
            ocr_data={"hemoglobin": 10.2, "creatinine": 2.1, "ldl": 180},
            demographics={"age": 65, "sex": "F"},
        )

        assert len(result["condition_probabilities"]) == 18
        assert result["diagnostic_confidence"] > 0
