from __future__ import annotations

"""
Engine — Pipeline Orchestrator

Coordinates all 6 layers into a single analysis pipeline.
"""
import uuid
import logging

from models.schemas import Demographics, EngineResult
from layers.ocr_parser import parse_ocr_output
from layers.input_standardization import build_patient_state_vector
from layers.abnormality_detection import detect_abnormalities
from layers.cross_organ_risk import map_to_cardiac_risk
from layers.condition_probability import estimate_condition_probabilities
from layers.test_optimization import rank_tests, recommend_initial_tests
from layers.sequential_controller import (
    calculate_diagnostic_confidence,
    should_continue_testing,
    get_recommendation_summary,
)
from config import Config

logger = logging.getLogger(__name__)


class CardiacLabEngine:
    """
    Main KRA pipeline orchestrator.

    Flow:
      OCR Data → Input Standardization → Abnormality Detection →
      Cross-Organ Risk → Condition Probability → Test Optimization →
      Sequential Controller → Result
    """

    def __init__(self):
        self._sessions = {}  # In-memory session store (fallback if Supabase unavailable)

    def analyze_initial(
        self,
        ocr_data: dict,
        demographics: dict,
        tests_already_done: list[str] = None,
        session_id: str = None,
    ) -> dict:
        """
        Run the full analysis pipeline on initial lab data.

        Args:
            ocr_data: Google OCR output (structured or raw)
            demographics: {"age": int, "sex": "M"|"F"}
            tests_already_done: Optional list of tests already performed
            session_id: Optional session ID (auto-generated if not provided)

        Returns:
            Complete EngineResult as dict
        """
        if session_id is None:
            session_id = str(uuid.uuid4())

        if tests_already_done is None:
            tests_already_done = []

        demo = Demographics(
            age=demographics.get("age", 50),
            sex=demographics.get("sex", "M").upper(),
        )

        logger.info(f"[{session_id}] Starting initial analysis for "
                     f"{demo.age}yo {demo.sex}")

        # Layer 0: OCR Parsing
        lab_values = parse_ocr_output(ocr_data)
        logger.info(f"[{session_id}] Parsed {len(lab_values)} lab values from OCR")

        # Track which tests were in the report as "already done"
        parsed_test_names = [lv.canonical_name for lv in lab_values]
        all_done = list(set(tests_already_done + parsed_test_names))

        # Run the 6-layer pipeline
        result = self._run_pipeline(
            lab_values=lab_values,
            demographics=demo,
            tests_already_done=all_done,
            session_id=session_id,
            iteration=1,
        )

        # Store session state
        self._sessions[session_id] = {
            "demographics": demo.to_dict(),
            "lab_values": {lv.canonical_name: lv.to_dict() for lv in lab_values},
            "tests_done": all_done,
            "iteration": 1,
            "last_result": result,
        }

        return result

    def analyze_update(
        self,
        session_id: str,
        new_ocr_data: dict,
    ) -> dict:
        """
        Update analysis with new test results (sequential recommendation flow).

        Args:
            session_id: Existing session ID
            new_ocr_data: New OCR data with additional test results

        Returns:
            Updated EngineResult as dict
        """
        session = self._sessions.get(session_id)
        if not session:
            raise ValueError(f"Session '{session_id}' not found")

        demo = Demographics(**session["demographics"])
        iteration = session["iteration"] + 1

        logger.info(f"[{session_id}] Update iteration {iteration}")

        # Parse new results
        new_lab_values = parse_ocr_output(new_ocr_data)
        logger.info(f"[{session_id}] Parsed {len(new_lab_values)} new lab values")

        # Merge with existing lab values
        from models.schemas import LabValue
        existing_values = []
        for name, data in session["lab_values"].items():
            existing_values.append(LabValue(
                canonical_name=data["canonical_name"],
                value=data["value"],
                unit=data["unit"],
                original_name=data.get("original_name", ""),
            ))

        # Override existing with new values
        existing_map = {lv.canonical_name: lv for lv in existing_values}
        for nlv in new_lab_values:
            existing_map[nlv.canonical_name] = nlv

        merged_values = list(existing_map.values())

        # Update done tests
        new_test_names = [lv.canonical_name for lv in new_lab_values]
        all_done = list(set(session["tests_done"] + new_test_names))

        # Re-run pipeline
        result = self._run_pipeline(
            lab_values=merged_values,
            demographics=demo,
            tests_already_done=all_done,
            session_id=session_id,
            iteration=iteration,
        )

        # Update session
        session["lab_values"] = {lv.canonical_name: lv.to_dict() for lv in merged_values}
        session["tests_done"] = all_done
        session["iteration"] = iteration
        session["last_result"] = result

        return result

    def get_session_state(self, session_id: str) -> dict:
        """Get the current state of a session."""
        session = self._sessions.get(session_id)
        if not session:
            return None

        return {
            "session_id": session_id,
            "demographics": session["demographics"],
            "iteration": session["iteration"],
            "tests_done": session["tests_done"],
            "last_result": session.get("last_result"),
        }

    def recommend_initial(self, demographics: dict) -> dict:
        """
        Recommend initial tests when NO lab data is available.

        Args:
            demographics: {"age": int, "sex": "M"|"F"}

        Returns:
            Dict with recommended panels, individual tests, and reasoning
        """
        logger.info(
            f"Recommending initial tests for "
            f"{demographics.get('age', '?')}yo {demographics.get('sex', '?')}"
        )
        result = recommend_initial_tests(demographics)
        result["demographics"] = demographics
        return result

    def _run_pipeline(
        self,
        lab_values: list,
        demographics: Demographics,
        tests_already_done: list[str],
        session_id: str,
        iteration: int,
    ) -> dict:
        """
        Execute the 6-layer pipeline.
        """
        # Layer 1: Input Standardization
        state_vector = build_patient_state_vector(lab_values, demographics)
        logger.info(f"[{session_id}] L1: State vector built with "
                     f"{len(state_vector)} parameters")

        # Layer 2: Abnormality Detection
        abnormality_profile = detect_abnormalities(state_vector)
        abnormal_count = sum(
            1 for f in abnormality_profile.values()
            if f.status not in ("normal", "unavailable")
        )
        logger.info(f"[{session_id}] L2: {abnormal_count} abnormalities detected")

        # Layer 3: Cross-Organ Risk Mapping
        risk_entries, pathway_scores = map_to_cardiac_risk(abnormality_profile)
        logger.info(f"[{session_id}] L3: {len(risk_entries)} cross-organ risk "
                     f"pathways activated")

        # Layer 4: Condition Probability Estimation
        condition_probs = estimate_condition_probabilities(
            abnormality_profile, state_vector, risk_entries
        )
        top_condition = max(condition_probs, key=condition_probs.get)
        logger.info(f"[{session_id}] L4: Top condition = {top_condition} "
                     f"(P={condition_probs[top_condition]:.3f})")

        # Layer 5: Minimal Test Optimization
        recommended_tests = rank_tests(
            condition_probs,
            tests_already_done,
            max_tests=Config.MAX_RECOMMENDED_TESTS,
        )
        logger.info(f"[{session_id}] L5: {len(recommended_tests)} tests recommended")

        # Layer 6: Sequential Controller
        confidence = calculate_diagnostic_confidence(condition_probs)
        continue_testing = should_continue_testing(
            condition_probs, iteration, recommended_tests, confidence
        )
        summary = get_recommendation_summary(condition_probs, confidence, iteration)

        logger.info(f"[{session_id}] L6: Confidence={confidence:.3f}, "
                     f"Continue={continue_testing}")

        # Build result
        result = EngineResult(
            session_id=session_id,
            iteration=iteration,
            patient_demographics=demographics.to_dict(),
            parsed_lab_values={
                name: lv.to_dict() for name, lv in state_vector.items()
            },
            abnormality_profile={
                name: flag.to_dict() for name, flag in abnormality_profile.items()
            },
            cardiovascular_risk_vector={
                k: round(v, 4) for k, v in pathway_scores.items()
            },
            condition_probabilities=condition_probs,
            recommended_tests=recommended_tests,
            diagnostic_confidence=confidence,
            should_continue=continue_testing,
            tests_already_done=tests_already_done,
        )

        result_dict = result.to_dict()
        result_dict["summary"] = summary
        result_dict["cross_organ_details"] = [
            entry.to_dict() for entry in risk_entries
        ]

        return result_dict
