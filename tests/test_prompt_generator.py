"""
Phase 6 — Tests for the Prompt Generator.

Run with: python -m pytest tests/test_prompt_generator.py -v
"""

from inference.schemas import ClaimInput, RuleEngineResult, DecisionResult, MLPrediction
from inference.prompt_generator import build_prompt


def _claim() -> ClaimInput:
    return ClaimInput(
        claim_id="CLM001",
        patient={"name": "John Doe"},
        diagnosis={"code": "E11.9"},
        procedure={"code": "99213"},
        provider={},
        insurance={},
        clinical_information={},
    )


def _rule_result() -> RuleEngineResult:
    return RuleEngineResult(
        rule_status="PEND_NURSE_REVIEW",
        matched_rules=["DOCUMENTATION_INCOMPLETE"],
        reasons=["Required clinical documentation is missing"],
    )


def _decision() -> DecisionResult:
    return DecisionResult(
        decision="PEND_NURSE_REVIEW",
        priority="HIGH",
        criticality="MEDIUM",
        decision_reasons=["Required clinical documentation is missing"],
    )


def _policy_context() -> list[dict[str, str]]:
    return [
        {"policy_id": "POL-002", "content": "Clinical documentation must establish medical necessity."},
    ]


def test_prompt_is_a_non_empty_string():
    prompt = build_prompt(_claim(), _rule_result(), _decision(), _policy_context())

    assert isinstance(prompt, str)
    assert len(prompt) > 0


def test_prompt_contains_claim_id():
    prompt = build_prompt(_claim(), _rule_result(), _decision(), _policy_context())
    assert "CLM001" in prompt


def test_prompt_contains_decision_info():
    prompt = build_prompt(_claim(), _rule_result(), _decision(), _policy_context())
    assert "PEND_NURSE_REVIEW" in prompt
    assert "HIGH" in prompt
    assert "MEDIUM" in prompt


def test_prompt_contains_policy_context():
    prompt = build_prompt(_claim(), _rule_result(), _decision(), _policy_context())
    assert "POL-002" in prompt
    assert "medical necessity" in prompt


def test_prompt_works_with_null_ml_result_placeholder():
    """At this stage ML is not ready, so a null placeholder must be usable."""
    prompt = build_prompt(_claim(), _rule_result(), _decision(), _policy_context())

    assert "\"priority\": null" in prompt
    assert "\"criticality\": null" in prompt


def test_prompt_works_with_mock_ml_result():
    mock_ml = MLPrediction(priority="HIGH", criticality="MEDIUM")
    prompt = build_prompt(_claim(), _rule_result(), _decision(), _policy_context(), ml_result=mock_ml)

    assert "\"priority\": \"HIGH\"" in prompt
    assert "\"criticality\": \"MEDIUM\"" in prompt


def test_prompt_instructs_explanation_only_no_decision_override():
    prompt = build_prompt(_claim(), _rule_result(), _decision(), _policy_context())

    assert "Do NOT change the decision" in prompt
    assert "explain" in prompt.lower()