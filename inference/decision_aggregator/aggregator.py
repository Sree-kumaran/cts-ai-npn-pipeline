"""
Phase 4 — Decision Aggregation Framework.

Combines the Rule Engine's output with the ML prediction (mocked until
Phase 10) to produce the final DecisionResult.

Aggregation logic:
  - If the Rule Engine already says PEND_NURSE_REVIEW, that decision wins
    outright (ML priority/criticality are still attached for context).
  - Otherwise, the ML priority/criticality are attached to an APPROVE
    decision.

Real XGBoost models are NOT loaded here — this component only accepts
already-computed MLPrediction objects, whether mock or real.
"""

from __future__ import annotations
from inference.schemas import RuleEngineResult, MLPrediction, DecisionResult


def aggregate_decision(
    rule_result: RuleEngineResult,
    ml_result: MLPrediction,
) -> DecisionResult:
    """
    Combine rule engine output and ML prediction into a final decision.

    Parameters
    ----------
    rule_result : RuleEngineResult
        Output of the Rule Engine (Phase 3).
    ml_result : MLPrediction
        Priority/criticality prediction — mock until Phase 10, real after.

    Returns
    -------
    DecisionResult
    """
    decision_reasons = list(rule_result.reasons)

    if rule_result.rule_status == "PEND_NURSE_REVIEW":
        decision = "PEND_NURSE_REVIEW"
    else:
        decision = "APPROVE"

    return DecisionResult(
        decision=decision,
        priority=ml_result.priority,
        criticality=ml_result.criticality,
        decision_reasons=decision_reasons,
    )


def mock_ml_prediction() -> MLPrediction:
    """
    Development-time mock ML result.

    This stands in for the real XGBoost models until Phase 10.
    DO NOT replace this with real model loading in this phase.
    """
    return MLPrediction(
        priority="HIGH",
        priority_confidence=None,
        criticality="MEDIUM",
        criticality_confidence=None,
    )