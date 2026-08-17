"""
Phase 4 — Tests for the Decision Aggregator.

Run with: python -m pytest tests/test_decision_aggregator.py -v
"""

from inference.schemas import RuleEngineResult, MLPrediction, DecisionResult
from inference.decision_aggregator.aggregator import (
    aggregate_decision,
    mock_ml_prediction,
)


def test_approve_when_no_rules_matched():
    rule_result = RuleEngineResult(rule_status="APPROVE", matched_rules=[], reasons=[])
    ml_result = MLPrediction(priority="LOW", criticality="LOW")

    decision = aggregate_decision(rule_result, ml_result)

    assert isinstance(decision, DecisionResult)
    assert decision.decision == "APPROVE"
    assert decision.priority == "LOW"
    assert decision.criticality == "LOW"
    assert decision.decision_reasons == []


def test_pend_nurse_review_when_rules_matched():
    rule_result = RuleEngineResult(
        rule_status="PEND_NURSE_REVIEW",
        matched_rules=["DOCUMENTATION_INCOMPLETE"],
        reasons=["Required clinical documentation is missing"],
    )
    ml_result = MLPrediction(priority="HIGH", criticality="MEDIUM")

    decision = aggregate_decision(rule_result, ml_result)

    assert decision.decision == "PEND_NURSE_REVIEW"
    assert decision.priority == "HIGH"
    assert decision.criticality == "MEDIUM"
    assert decision.decision_reasons == ["Required clinical documentation is missing"]


def test_multiple_reasons_are_preserved():
    rule_result = RuleEngineResult(
        rule_status="PEND_NURSE_REVIEW",
        matched_rules=["DIAGNOSIS_MISSING", "INSURANCE_INFO_MISSING"],
        reasons=["Diagnosis information is missing", "Insurance information is missing"],
    )
    ml_result = MLPrediction(priority="MEDIUM", criticality="LOW")

    decision = aggregate_decision(rule_result, ml_result)

    assert decision.decision == "PEND_NURSE_REVIEW"
    assert len(decision.decision_reasons) == 2


def test_ml_result_with_none_values_is_handled():
    """ML placeholder (Phase 6 style) with null priority/criticality."""
    rule_result = RuleEngineResult(rule_status="APPROVE", matched_rules=[], reasons=[])
    ml_result = MLPrediction(priority=None, criticality=None)

    decision = aggregate_decision(rule_result, ml_result)

    assert decision.decision == "APPROVE"
    assert decision.priority is None
    assert decision.criticality is None


def test_mock_ml_prediction_shape():
    """The mock ML function must return a valid MLPrediction usable in dev."""
    mock = mock_ml_prediction()

    assert isinstance(mock, MLPrediction)
    assert mock.priority == "HIGH"
    assert mock.criticality == "MEDIUM"


def test_aggregator_with_mock_ml_end_to_end():
    """Simulate the full mock flow: rule engine result + mock ML -> decision."""
    rule_result = RuleEngineResult(
        rule_status="PEND_NURSE_REVIEW",
        matched_rules=["DOCUMENTATION_INCOMPLETE"],
        reasons=["Required clinical documentation is missing"],
    )
    ml_result = mock_ml_prediction()

    decision = aggregate_decision(rule_result, ml_result)

    assert decision.decision == "PEND_NURSE_REVIEW"
    assert decision.priority == "HIGH"
    assert decision.criticality == "MEDIUM"