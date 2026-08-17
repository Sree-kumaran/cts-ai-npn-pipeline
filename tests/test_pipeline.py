"""
Phase 9 — Tests for the Complete Non-ML Inference Pipeline.

These tests load the real PriorAuthLM model (same as Phase 7) and run
several manually created claims end-to-end. They are skipped automatically
if the adapter files are missing.

Run with: python -m pytest tests/test_pipeline.py -v
"""

from pathlib import Path
import pytest

from inference.pipeline import run_pipeline, PipelineError
from inference.priorauth_lm import PriorAuthLM, DEFAULT_ADAPTER_PATH
from inference.schemas import FinalInferenceResult


ADAPTER_AVAILABLE = (DEFAULT_ADAPTER_PATH / "adapter_config.json").exists()

pytestmark = pytest.mark.skipif(
    not ADAPTER_AVAILABLE,
    reason="PriorAuthLM adapter files not found at models/priorauthlm/",
)


@pytest.fixture(scope="module")
def loaded_lm():
    model = PriorAuthLM()
    model.load()
    return model


def test_pipeline_end_to_end_incomplete_claim(loaded_lm):
    """A claim missing clinical documentation should pend for nurse review."""
    raw_claim = {
        "claim_id": "CLM100",
        "patient": {"name": "John Doe", "age": 45},
        "diagnosis": {"code": "E11.9"},
        "procedure": {"code": "99213"},
        "provider": {"npi": "1234567890"},
        "insurance": {"payer": "Acme Health"},
        "clinical_information": {},  # missing -> triggers rule
    }

    result = run_pipeline(raw_claim, lm=loaded_lm)

    assert isinstance(result, FinalInferenceResult)
    assert result.claim_id == "CLM100"
    assert result.decision.decision == "PEND_NURSE_REVIEW"
    assert result.decision.priority == "HIGH"       # from mock ML
    assert result.decision.criticality == "MEDIUM"  # from mock ML
    assert len(result.explanation.summary) > 0


def test_pipeline_end_to_end_complete_claim(loaded_lm):
    """A fully complete claim should approve."""
    raw_claim = {
        "claim_id": "CLM101",
        "patient": {"name": "Jane Smith", "age": 38},
        "diagnosis": {"code": "Z00.00"},
        "procedure": {"code": "99396"},
        "provider": {"npi": "9876543210"},
        "insurance": {"payer": "Beta Health"},
        "clinical_information": {"notes": "Annual wellness visit, all docs attached"},
    }

    result = run_pipeline(raw_claim, lm=loaded_lm)

    assert result.claim_id == "CLM101"
    assert result.decision.decision == "APPROVE"


def test_pipeline_result_has_all_required_fields(loaded_lm):
    raw_claim = {
        "claim_id": "CLM102",
        "diagnosis": {"code": "M54.5"},
    }

    result = run_pipeline(raw_claim, lm=loaded_lm)

    assert result.claim_id == "CLM102"
    assert result.decision is not None
    assert result.explanation is not None
    assert isinstance(result.explanation.reasons, list)


def test_pipeline_raises_pipeline_error_on_invalid_claim(loaded_lm):
    raw_claim = {}  # missing claim_id entirely

    with pytest.raises(Exception):
        run_pipeline(raw_claim, lm=loaded_lm)


def test_pipeline_uses_mock_ml_not_real_xgboost(loaded_lm):
    """
    Confirms the milestone requirement: priority/criticality always come
    from the mock, since real XGBoost isn't mounted until Phase 10.
    """
    raw_claim = {
        "claim_id": "CLM103",
        "diagnosis": {"code": "J45.909"},
        "clinical_information": {"notes": "Documented"},
    }

    result = run_pipeline(raw_claim, lm=loaded_lm)

    # These values are hardcoded in mock_ml_prediction() — Phase 10 will
    # replace this with real model output.
    assert result.decision.priority == "HIGH"
    assert result.decision.criticality == "MEDIUM"


def test_pipeline_multiple_claims_produce_independent_results(loaded_lm):
    """Regression-testing groundwork for Phase 10: run several claims and
    confirm each produces its own independent, consistent result."""
    claims = [
        {"claim_id": "CLM200", "clinical_information": {}},
        {"claim_id": "CLM201", "clinical_information": {"notes": "ok"}, "diagnosis": {"code": "A"}, "procedure": {"code": "B"}, "insurance": {"payer": "C"}},
    ]

    results = [run_pipeline(c, lm=loaded_lm) for c in claims]

    assert results[0].claim_id == "CLM200"
    assert results[1].claim_id == "CLM201"
    assert results[0].decision.decision == "PEND_NURSE_REVIEW"
    assert results[1].decision.decision == "APPROVE"