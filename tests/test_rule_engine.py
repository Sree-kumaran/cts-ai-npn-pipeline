"""
Phase 3 — Tests for the Rule Engine.

Run with: python -m pytest tests/test_rule_engine.py -v
"""

from inference.schemas import ClaimInput, RuleEngineResult
from inference.rule_engine import run_rule_engine


def _full_claim(**overrides) -> ClaimInput:
    """Helper: builds a fully populated claim, with optional field overrides."""
    base = dict(
        claim_id="CLM001",
        patient={"name": "John Doe", "age": 45},
        diagnosis={"code": "E11.9"},
        procedure={"code": "99213"},
        provider={"npi": "1234567890"},
        insurance={"payer": "Acme Health"},
        clinical_information={"notes": "Routine follow-up"},
    )
    base.update(overrides)
    return ClaimInput(**base)


def test_fully_complete_claim_approves():
    claim = _full_claim()
    result = run_rule_engine(claim)

    assert isinstance(result, RuleEngineResult)
    assert result.rule_status == "APPROVE"
    assert result.matched_rules == []
    assert result.reasons == []


def test_missing_clinical_documentation_pends_review():
    claim = _full_claim(clinical_information={})
    result = run_rule_engine(claim)

    assert result.rule_status == "PEND_NURSE_REVIEW"
    assert "DOCUMENTATION_INCOMPLETE" in result.matched_rules
    assert "Required clinical documentation is missing" in result.reasons


def test_missing_diagnosis_pends_review():
    claim = _full_claim(diagnosis={})
    result = run_rule_engine(claim)

    assert result.rule_status == "PEND_NURSE_REVIEW"
    assert "DIAGNOSIS_MISSING" in result.matched_rules


def test_missing_procedure_pends_review():
    claim = _full_claim(procedure={})
    result = run_rule_engine(claim)

    assert result.rule_status == "PEND_NURSE_REVIEW"
    assert "PROCEDURE_MISSING" in result.matched_rules


def test_missing_insurance_pends_review():
    claim = _full_claim(insurance={})
    result = run_rule_engine(claim)

    assert result.rule_status == "PEND_NURSE_REVIEW"
    assert "INSURANCE_INFO_MISSING" in result.matched_rules


def test_multiple_missing_fields_collects_all_reasons():
    claim = _full_claim(diagnosis={}, insurance={})
    result = run_rule_engine(claim)

    assert result.rule_status == "PEND_NURSE_REVIEW"
    assert "DIAGNOSIS_MISSING" in result.matched_rules
    assert "INSURANCE_INFO_MISSING" in result.matched_rules
    assert len(result.matched_rules) == 2
    assert len(result.reasons) == 2


def test_rule_engine_does_not_depend_on_ml():
    """Sanity check: rule engine works with no ML imports/mocks involved."""
    claim = _full_claim()
    result = run_rule_engine(claim)
    assert result.rule_status in {"APPROVE", "PEND_NURSE_REVIEW"}