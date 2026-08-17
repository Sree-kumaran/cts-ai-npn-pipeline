"""
Phase 8 — Tests for the Decoder + JSON Validator.

Run with: python -m pytest tests/test_decoder.py -v
"""

import pytest

from inference.schemas import DecisionResult
from inference.decoder import (
    decode_raw_output,
    validate_explanation_schema,
    check_no_decision_override,
    decode_and_validate,
    ExplanationValidationError,
)


def _decision(decision="PEND_NURSE_REVIEW") -> DecisionResult:
    return DecisionResult(
        decision=decision,
        priority="HIGH",
        criticality="MEDIUM",
        decision_reasons=["Required clinical documentation is missing"],
    )


# --- decode_raw_output ------------------------------------------------------

def test_decode_valid_plain_json():
    raw = '{"summary": "Docs missing", "reasons": ["Missing clinical notes"]}'
    parsed = decode_raw_output(raw)
    assert parsed["summary"] == "Docs missing"


def test_decode_json_wrapped_in_markdown_fence():
    raw = '```json\n{"summary": "Docs missing", "reasons": ["Missing clinical notes"]}\n```'
    parsed = decode_raw_output(raw)
    assert parsed["summary"] == "Docs missing"


def test_decode_json_with_surrounding_text():
    raw = 'Here is the explanation:\n{"summary": "Docs missing", "reasons": []}\nEnd of response.'
    parsed = decode_raw_output(raw)
    assert parsed["summary"] == "Docs missing"


def test_decode_malformed_json_raises():
    raw = '{"summary": "Docs missing", "reasons": [}'
    with pytest.raises(ExplanationValidationError, match="Malformed JSON"):
        decode_raw_output(raw)


def test_decode_no_json_present_raises():
    raw = "I could not generate a structured response."
    with pytest.raises(ExplanationValidationError, match="No JSON object found"):
        decode_raw_output(raw)


# --- validate_explanation_schema -------------------------------------------

def test_validate_schema_success():
    parsed = {"summary": "Docs missing", "reasons": ["Missing clinical notes"]}
    result = validate_explanation_schema(parsed)
    assert result.summary == "Docs missing"
    assert result.reasons == ["Missing clinical notes"]


def test_validate_schema_missing_summary_raises():
    parsed = {"reasons": ["Missing clinical notes"]}
    with pytest.raises(ExplanationValidationError, match="Missing required field"):
        validate_explanation_schema(parsed)


def test_validate_schema_accepts_reasoning_as_summary_alias():
    """This specific PriorAuthLM adapter uses 'reasoning' instead of 'summary'."""
    parsed = {"reasoning": "Docs missing, pended for review.", "recommendation": "PEND_NURSE_REVIEW"}
    result = validate_explanation_schema(parsed)
    assert result.summary == "Docs missing, pended for review."
    assert result.reasons == []


def test_validate_schema_missing_reasons_defaults_to_empty_list():
    """'reasons' is optional — defaults to [] rather than raising."""
    parsed = {"summary": "Docs missing"}
    result = validate_explanation_schema(parsed)
    assert result.summary == "Docs missing"
    assert result.reasons == []

# --- check_no_decision_override ---------------------------------------------

def test_no_decision_field_is_allowed():
    parsed = {"summary": "Docs missing", "reasons": []}
    check_no_decision_override(parsed, _decision())  # should not raise


def test_matching_decision_field_is_allowed():
    parsed = {"decision": "PEND_NURSE_REVIEW", "summary": "Docs missing", "reasons": []}
    check_no_decision_override(parsed, _decision())  # should not raise


def test_conflicting_decision_field_raises():
    parsed = {"decision": "APPROVE", "summary": "Docs missing", "reasons": []}
    with pytest.raises(ExplanationValidationError, match="hallucinated decision override"):
        check_no_decision_override(parsed, _decision())


# --- decode_and_validate (full pipeline) -------------------------------------

def test_full_decode_and_validate_success():
    raw = '{"summary": "Docs missing", "reasons": ["Missing clinical notes"]}'
    result = decode_and_validate(raw, _decision())
    assert result.summary == "Docs missing"


def test_full_decode_and_validate_rejects_hallucinated_decision():
    raw = '{"decision": "APPROVE", "summary": "Approved", "reasons": []}'
    with pytest.raises(ExplanationValidationError, match="hallucinated decision override"):
        decode_and_validate(raw, _decision())


def test_full_decode_and_validate_falls_back_to_raw_text_when_no_json():
    """No JSON present at all -> raw text becomes the summary instead of failing."""
    raw = "not even json"
    result = decode_and_validate(raw, _decision())
    assert result.summary == "not even json"
    assert result.reasons == []