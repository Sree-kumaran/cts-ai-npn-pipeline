"""
Phase 3 — Rule Engine Integration.

Applies deterministic business rules to a canonical ClaimInput and produces
a RuleEngineResult. This component works completely independently of ML —
no XGBoost, no PriorAuthLM, no mocks needed here.
"""

from __future__ import annotations
from inference.schemas import ClaimInput, RuleEngineResult


# ---------------------------------------------------------------------------
# Individual rule checks
# ---------------------------------------------------------------------------

def _check_missing_clinical_documentation(claim: ClaimInput) -> str | None:
    """Flag if clinical_information is empty."""
    if not claim.clinical_information:
        return "DOCUMENTATION_INCOMPLETE"
    return None


def _check_missing_diagnosis(claim: ClaimInput) -> str | None:
    """Flag if diagnosis info is missing."""
    if not claim.diagnosis:
        return "DIAGNOSIS_MISSING"
    return None


def _check_missing_procedure(claim: ClaimInput) -> str | None:
    """Flag if procedure info is missing."""
    if not claim.procedure:
        return "PROCEDURE_MISSING"
    return None


def _check_missing_insurance(claim: ClaimInput) -> str | None:
    """Flag if insurance info is missing."""
    if not claim.insurance:
        return "INSURANCE_INFO_MISSING"
    return None


# Rule registry: each entry maps a rule name -> (check function, human reason)
_RULES = [
    (_check_missing_clinical_documentation, "Required clinical documentation is missing"),
    (_check_missing_diagnosis, "Diagnosis information is missing"),
    (_check_missing_procedure, "Procedure information is missing"),
    (_check_missing_insurance, "Insurance information is missing"),
]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_rule_engine(claim: ClaimInput) -> RuleEngineResult:
    """
    Run all business rules against a canonical claim.

    Returns
    -------
    RuleEngineResult
        rule_status is:
          - "PEND_NURSE_REVIEW" if any rule matched
          - "APPROVE" if no rules matched (nothing flagged)
    """
    matched_rules: list[str] = []
    reasons: list[str] = []

    for check_fn, reason_text in _RULES:
        matched = check_fn(claim)
        if matched:
            matched_rules.append(matched)
            reasons.append(reason_text)

    rule_status = "PEND_NURSE_REVIEW" if matched_rules else "APPROVE"

    return RuleEngineResult(
        rule_status=rule_status,
        matched_rules=matched_rules,
        reasons=reasons,
    )