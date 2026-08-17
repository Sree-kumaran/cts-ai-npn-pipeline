"""
Phase 5 — RAG Integration.

Retrieves relevant policy context for a given claim. This component only
RETRIEVES information — it does NOT make any claim decisions.

For this phase, retrieval runs against a small in-memory policy store
(a stand-in for a real vector DB / embedding search, which can be swapped
in later without changing the interface).
"""

from __future__ import annotations
from inference.schemas import ClaimInput


class PolicyDocument:
    """A single retrievable policy document."""

    def __init__(self, policy_id: str, content: str, keywords: list[str]):
        self.policy_id = policy_id
        self.content = content
        self.keywords = keywords


# ---------------------------------------------------------------------------
# In-memory policy store (placeholder for a real RAG index/vector DB)
# ---------------------------------------------------------------------------

_POLICY_STORE: list[PolicyDocument] = [
    PolicyDocument(
        policy_id="POL-001",
        content="Prior authorization is required for all procedures classified as elective or non-emergency.",
        keywords=["procedure", "authorization", "elective"],
    ),
    PolicyDocument(
        policy_id="POL-002",
        content="Clinical documentation must establish medical necessity before a claim can be approved.",
        keywords=["clinical", "documentation", "necessity"],
    ),
    PolicyDocument(
        policy_id="POL-003",
        content="Claims missing diagnosis codes will be automatically pended for nurse review.",
        keywords=["diagnosis", "pend", "review"],
    ),
    PolicyDocument(
        policy_id="POL-004",
        content="Insurance eligibility must be verified prior to procedure approval.",
        keywords=["insurance", "eligibility", "procedure"],
    ),
]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def retrieve_policy_context(claim: ClaimInput, top_k: int = 2) -> list[dict[str, str]]:
    """
    Retrieve the most relevant policy documents for a given claim.

    This is a simple keyword-overlap retriever — a placeholder for a real
    embedding-based RAG system. The interface (input: ClaimInput,
    output: list of {policy_id, content}) is what matters and won't change
    when the real retriever is swapped in.

    Parameters
    ----------
    claim : ClaimInput
    top_k : int
        Max number of policy documents to return.

    Returns
    -------
    list[dict]
        Each dict has "policy_id" and "content".
    """
    claim_text_parts = [
        str(claim.diagnosis),
        str(claim.procedure),
        str(claim.insurance),
        str(claim.clinical_information),
    ]
    claim_text = " ".join(claim_text_parts).lower()

    scored: list[tuple[int, PolicyDocument]] = []
    for doc in _POLICY_STORE:
        score = sum(1 for kw in doc.keywords if kw in claim_text)
        scored.append((score, doc))

    # Sort by score descending; ties keep original order (stable sort)
    scored.sort(key=lambda pair: pair[0], reverse=True)

    top_docs = [doc for score, doc in scored[:top_k]]

    return [
        {"policy_id": doc.policy_id, "content": doc.content}
        for doc in top_docs
    ]