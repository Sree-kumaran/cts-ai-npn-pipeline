"""
Phase 2 — Tests for the Claim Extractor.

Run with: pytest tests/test_extractor.py -v
"""

import pytest
from inference.extractor import extract_claim, ClaimExtractionError
from inference.schemas import ClaimInput


def test_extract_valid_claim():
    raw_claim = {
        "claim_id": "CLM001",
        "patient": {"name": "John Doe", "age": 45},
        "diagnosis": {"code": "E11.9", "description": "Type 2 diabetes"},
        "procedure": {"code": "99213"},
        "provider": {"npi": "1234567890"},
        "insurance": {"payer": "Acme Health"},
        "clinical_information": {"notes": "Routine follow-up"},
    }

    result = extract_claim(raw_claim)

    assert isinstance(result, ClaimInput)
    assert result.claim_id == "CLM001"
    assert result.patient["name"] == "John Doe"
    assert result.diagnosis["code"] == "E11.9"


def test_extract_claim_with_missing_optional_fields():
    raw_claim = {"claim_id": "CLM002"}

    result = extract_claim(raw_claim)

    assert result.claim_id == "CLM002"
    assert result.patient == {}
    assert result.diagnosis == {}
    assert result.procedure == {}
    assert result.provider == {}
    assert result.insurance == {}
    assert result.clinical_information == {}


def test_extract_claim_missing_claim_id_raises():
    raw_claim = {"patient": {"name": "Jane Doe"}}

    with pytest.raises(ClaimExtractionError, match="claim_id is required"):
        extract_claim(raw_claim)


def test_extract_claim_non_string_claim_id_raises():
    raw_claim = {"claim_id": 12345}

    with pytest.raises(ClaimExtractionError, match="claim_id is required"):
        extract_claim(raw_claim)


def test_extract_claim_not_a_dict_raises():
    with pytest.raises(ClaimExtractionError, match="must be a dictionary"):
        extract_claim("not a dict")


def test_extract_multiple_claims_produce_consistent_json():
    """Feed several manually created claims and verify consistent structure."""
    raw_claims = [
        {"claim_id": "CLM010", "patient": {"name": "A"}},
        {"claim_id": "CLM011", "diagnosis": {"code": "Z00.00"}},
        {"claim_id": "CLM012"},
    ]

    results = [extract_claim(c) for c in raw_claims]

    for r in results:
        assert set(r.model_dump().keys()) == {
            "claim_id", "patient", "diagnosis", "procedure",
            "provider", "insurance", "clinical_information",
        }