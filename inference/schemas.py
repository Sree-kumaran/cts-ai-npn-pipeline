"""
Phase 1 — Core interfaces for the Prior Authorization Inference Pipeline.

These Pydantic models define the contract between every component in the
pipeline. No business logic, no ML, no rule logic — just data shape.
"""

from __future__ import annotations
from typing import Any, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 1. Claim Input (raw claim -> canonical JSON, built in Phase 2)
# ---------------------------------------------------------------------------

class ClaimInput(BaseModel):
    """Canonical representation of an incoming claim."""
    claim_id: str
    patient: dict[str, Any] = Field(default_factory=dict)
    diagnosis: dict[str, Any] = Field(default_factory=dict)
    procedure: dict[str, Any] = Field(default_factory=dict)
    provider: dict[str, Any] = Field(default_factory=dict)
    insurance: dict[str, Any] = Field(default_factory=dict)
    clinical_information: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 2. Rule Engine Result (built in Phase 3)
# ---------------------------------------------------------------------------

class RuleEngineResult(BaseModel):
    """Output of the deterministic business-rule engine."""
    rule_status: str            # e.g. "APPROVE", "DENY", "PEND_NURSE_REVIEW"
    matched_rules: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 3. ML Prediction (mocked until Phase 10, real XGBoost from Phase 10 onward)
# ---------------------------------------------------------------------------

class MLPrediction(BaseModel):
    """Output of the Priority + Criticality models."""
    priority: Optional[str] = None
    priority_confidence: Optional[float] = None
    criticality: Optional[str] = None
    criticality_confidence: Optional[float] = None


# ---------------------------------------------------------------------------
# 4. Decision Result (built in Phase 4 — Decision Aggregator)
# ---------------------------------------------------------------------------

class DecisionResult(BaseModel):
    """Final decision produced by combining rules + ML."""
    decision: str                # e.g. "APPROVE", "DENY", "PEND_NURSE_REVIEW"
    priority: Optional[str] = None
    criticality: Optional[str] = None
    decision_reasons: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 5. Explanation Result (built in Phase 7/8 — PriorAuthLM + Decoder)
# ---------------------------------------------------------------------------

class ExplanationResult(BaseModel):
    """Structured, validated explanation produced by PriorAuthLM."""
    summary: str
    reasons: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 6. Final Inference Result (assembled in Phase 9 — full pipeline output)
# ---------------------------------------------------------------------------

class FinalInferenceResult(BaseModel):
    """The complete result returned to the Backend / Frontend."""
    claim_id: str
    decision: DecisionResult
    explanation: ExplanationResult