"""
Phase 5 — Tests for the RAG retrieval component.

Run with: python -m pytest tests/test_rag.py -v
"""

from inference.schemas import ClaimInput
from inference.rag import retrieve_policy_context


def _claim(**overrides) -> ClaimInput:
    base = dict(
        claim_id="CLM001",
        patient={"name": "John Doe"},
        diagnosis={},
        procedure={},
        provider={},
        insurance={},
        clinical_information={},
    )
    base.update(overrides)
    return ClaimInput(**base)


def test_retrieve_returns_list_of_policy_dicts():
    claim = _claim()
    results = retrieve_policy_context(claim)

    assert isinstance(results, list)
    for item in results:
        assert "policy_id" in item
        assert "content" in item


def test_retrieve_respects_top_k():
    claim = _claim()
    results = retrieve_policy_context(claim, top_k=1)

    assert len(results) == 1


def test_retrieve_never_exceeds_policy_store_size():
    claim = _claim()
    results = retrieve_policy_context(claim, top_k=100)

    assert len(results) <= 4  # total number of policies in the store


def test_retrieve_prioritizes_relevant_policy_for_procedure():
    claim = _claim(procedure={"code": "99213", "type": "elective procedure"})
    results = retrieve_policy_context(claim, top_k=1)

    assert results[0]["policy_id"] == "POL-001"


def test_retrieve_prioritizes_relevant_policy_for_documentation():
    claim = _claim(clinical_information={"notes": "clinical documentation attached"})
    results = retrieve_policy_context(claim, top_k=1)

    assert results[0]["policy_id"] == "POL-002"


def test_retrieve_does_not_make_decisions():
    """Sanity check: RAG output only contains policy_id/content, never a decision field."""
    claim = _claim()
    results = retrieve_policy_context(claim)

    for item in results:
        assert set(item.keys()) == {"policy_id", "content"}