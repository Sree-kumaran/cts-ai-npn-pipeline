"""
Phase 2 — Claim Input & Canonical JSON.

Takes raw claim data (as it would arrive from the Backend/Provider) and
normalizes it into the canonical ClaimInput schema defined in Phase 1.

Every downstream component (Rule Engine, RAG, Prompt Generator, etc.)
will only ever consume ClaimInput — never raw claim dicts.
"""

from __future__ import annotations
from typing import Any

from inference.schemas import ClaimInput


class ClaimExtractionError(Exception):
    """Raised when a raw claim cannot be normalized into ClaimInput."""
    pass


def extract_claim(raw_claim: dict[str, Any]) -> ClaimInput:
    """
    Convert a raw claim dictionary into the canonical ClaimInput format.

    Parameters
    ----------
    raw_claim : dict
        Raw claim payload, e.g. as received from the Provider/Backend.
        Expected top-level keys (all optional except claim_id):
            claim_id, patient, diagnosis, procedure,
            provider, insurance, clinical_information

    Returns
    -------
    ClaimInput

    Raises
    ------
    ClaimExtractionError
        If required fields are missing or malformed.
    """
    if not isinstance(raw_claim, dict):
        raise ClaimExtractionError("raw_claim must be a dictionary.")

    claim_id = raw_claim.get("claim_id")
    if not claim_id or not isinstance(claim_id, str):
        raise ClaimExtractionError("claim_id is required and must be a string.")

    try:
        canonical = ClaimInput(
            claim_id=claim_id,
            patient=raw_claim.get("patient", {}) or {},
            diagnosis=raw_claim.get("diagnosis", {}) or {},
            procedure=raw_claim.get("procedure", {}) or {},
            provider=raw_claim.get("provider", {}) or {},
            insurance=raw_claim.get("insurance", {}) or {},
            clinical_information=raw_claim.get("clinical_information", {}) or {},
        )
    except Exception as exc:
        raise ClaimExtractionError(f"Failed to build canonical claim JSON: {exc}") from exc

    return canonical