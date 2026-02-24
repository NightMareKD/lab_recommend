"""
Data schemas for KRA Cardiac Lab Engine.
"""
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class AbnormalityStatus(str, Enum):
    CRITICAL_HIGH = "critical_high"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"
    CRITICAL_LOW = "critical_low"
    UNAVAILABLE = "unavailable"


@dataclass
class Demographics:
    age: int
    sex: str  # "M" or "F"

    def to_dict(self):
        return {"age": self.age, "sex": self.sex}


@dataclass
class LabValue:
    """A single parsed lab value."""
    canonical_name: str
    value: float
    unit: str
    original_name: str = ""
    ref_low: Optional[float] = None
    ref_high: Optional[float] = None
    critical_low: Optional[float] = None
    critical_high: Optional[float] = None

    def to_dict(self):
        return {
            "canonical_name": self.canonical_name,
            "value": self.value,
            "unit": self.unit,
            "original_name": self.original_name,
            "ref_low": self.ref_low,
            "ref_high": self.ref_high,
        }


@dataclass
class AbnormalityFlag:
    """Abnormality detection result for a single parameter."""
    parameter: str
    status: AbnormalityStatus
    value: float
    ref_low: Optional[float] = None
    ref_high: Optional[float] = None
    deviation_pct: float = 0.0

    def to_dict(self):
        return {
            "status": self.status.value,
            "value": self.value,
            "ref_low": self.ref_low,
            "ref_high": self.ref_high,
            "deviation_pct": round(self.deviation_pct, 2),
        }


@dataclass
class CrossOrganRisk:
    """A single cross-organ cardiovascular risk entry."""
    parameter: str
    organ: str
    pathway: str
    risk_score: float
    conditions_affected: list

    def to_dict(self):
        return {
            "organ": self.organ,
            "pathway": self.pathway,
            "risk_score": round(self.risk_score, 4),
            "conditions_affected": self.conditions_affected,
        }


@dataclass
class TestRecommendation:
    """A recommended lab test."""
    test_name: str
    edg: float
    priority: int
    justification: str
    conditions_resolved: list

    def to_dict(self):
        return {
            "test": self.test_name,
            "edg": round(self.edg, 4),
            "priority": self.priority,
            "justification": self.justification,
            "conditions_resolved": self.conditions_resolved,
        }


@dataclass
class EngineResult:
    """Complete output of one KRA analysis iteration."""
    session_id: str
    iteration: int
    patient_demographics: dict
    parsed_lab_values: dict
    abnormality_profile: dict
    cardiovascular_risk_vector: dict
    condition_probabilities: dict
    recommended_tests: list
    diagnostic_confidence: float
    should_continue: bool
    tests_already_done: list = field(default_factory=list)

    def to_dict(self):
        return {
            "session_id": self.session_id,
            "iteration": self.iteration,
            "patient_demographics": self.patient_demographics,
            "parsed_lab_values": self.parsed_lab_values,
            "abnormality_profile": self.abnormality_profile,
            "cardiovascular_risk_vector": self.cardiovascular_risk_vector,
            "condition_probabilities": {
                k: round(v, 4) for k, v in self.condition_probabilities.items()
            },
            "recommended_tests": self.recommended_tests,
            "diagnostic_confidence": round(self.diagnostic_confidence, 4),
            "should_continue": self.should_continue,
            "tests_already_done": self.tests_already_done,
        }
